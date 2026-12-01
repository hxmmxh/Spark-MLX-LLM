"""Direct block-KV attention must preserve token visibility and cache offsets."""

from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

from spark_mlx_llm import _qsa
from spark_mlx_llm.ops import _qsa_score, _qsa_sdpa
from spark_mlx_llm.spark3 import Model, ModelArgs

pytestmark = pytest.mark.skipif(
    not _qsa_sdpa.supports_m5_tensor_ops(), reason="requires M5 Metal TensorOps"
)


@pytest.mark.parametrize("m,h", [(1, 16), (4, 32), (8, 16)])
def test_block_attention_matches_independent_reference(m, h):
    rng = np.random.default_rng(170 + m)
    n, d = 4099, 256

    def tensor(shape):
        return mx.array(rng.normal(size=shape).astype(np.float32), mx.bfloat16)

    # Exercise head-major and strided feature/token views, including negative stride.
    q = tensor((1, m, h, d)).transpose(0, 2, 1, 3)
    k = tensor((1, 1, n, 2 * d))[..., 1::2]
    v = tensor((1, 1, n, d))[:, :, ::-1]
    positions = np.array([0, 1, 2, 3, 2051, 2052, n - 2, n - 1][-m:], np.int32)
    ids = np.r_[0, 1 + rng.choice(n // 4 - 1, size=511, replace=False)]
    ids = np.stack([rng.permutation(ids) for _ in positions]).astype(np.uint32)
    ids_view = mx.array(np.repeat(ids, 2, axis=-1))[None, ..., ::2]
    got = _qsa_sdpa.block_attention(q, k, v, ids_view, mx.array(positions), 4, 0.0625)
    out = np.asarray(got.astype(mx.float32))
    qq, kk, vv = [np.asarray(a.astype(mx.float32))[0] for a in (q, k, v)]
    for row, pos in enumerate(positions):
        complete = (pos + 1) // 4
        full = (ids[row, ids[row] < complete, None] * 4 + np.arange(4)).ravel()
        tokens = np.r_[full, np.arange(complete * 4, pos + 1)].astype(int)
        logits = (qq[:, row] @ kk[0, tokens].T) * 0.0625
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        expected = (p / p.sum(axis=-1, keepdims=True)) @ vv[0, tokens]
        np.testing.assert_allclose(out[0, :, row], expected, atol=0.012, rtol=0.01)


def test_fused_cached_model_and_dense_to_sparse_transition():
    mx.random.seed(221)
    args = ModelArgs(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
        vocab_size=64,
        layer_types=["full_attention"],
        sliding_window=8,
        q_lora_rank=8,
        qsa_block_attention=True,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        rope_parameters={
            "full_attention": {"rope_theta": 10000, "partial_rotary_factor": 0.125},
            "sliding_attention": {"rope_theta": 10000, "partial_rotary_factor": 0.125},
        },
    )
    model = Model(args)
    model.set_dtype(mx.bfloat16)
    model.eval()
    tokens = mx.array(
        np.random.default_rng(77).integers(0, 64, size=(1, 2062)), mx.int32
    )

    def run():
        cache = model.make_cache()
        tail = []
        for first, last in [(0, 2049), (2049, 2053), (2053, 2061), (2061, 2062)]:
            y = model(tokens[:, first:last], cache=cache)
            mx.eval(y)
            if first:
                tail.append(y)
        return np.asarray(mx.concatenate(tail, axis=1).astype(mx.float32))

    with patch.object(_qsa_sdpa, "supports", return_value=False):
        reference = run()
    with (
        patch.object(
            _qsa_score, "score_blocks", wraps=_qsa_score.score_blocks
        ) as scores,
        patch.object(
            _qsa_sdpa, "block_attention", wraps=_qsa_sdpa.block_attention
        ) as fused,
    ):
        result = run()
        assert [c.args[0].shape[1] for c in scores.call_args_list] == [4, 8, 1]
        assert [c.args[0].shape[2] for c in fused.call_args_list] == [4, 8, 1]
    np.testing.assert_allclose(result, reference, atol=0.025, rtol=0.025)
    # BF16 rounding can break an exact tie. Every returned winner must be
    # among the native path's maximum-logit tokens at the same input position.
    chosen = np.take_along_axis(reference, result.argmax(-1, keepdims=True), axis=-1)
    np.testing.assert_array_equal(chosen, reference.max(-1, keepdims=True))


def test_incomplete_first_block_and_masked_nan():
    # A large prefill may split within the first block. Poison future rows so
    # even a masked 0 * NaN leaking into PV is observable.
    q = mx.ones((1, 16, 3, 256), mx.bfloat16)
    k = mx.zeros((1, 1, 3, 256), mx.bfloat16)
    v = mx.broadcast_to(mx.array([1, 3, 8], mx.bfloat16)[None, None, :, None], k.shape)
    out = _qsa_sdpa.block_attention(
        q, k, v, mx.zeros((1, 3, 0), mx.uint32), mx.arange(3), 4, 0.0625
    )
    np.testing.assert_array_equal(
        np.asarray(out[0, 0, :, 0].astype(mx.float32)), [1, 2, 4]
    )
    k = mx.concatenate([mx.full((1, 1, 4, 256), float("nan"), mx.bfloat16), k], axis=2)
    v = mx.concatenate([mx.full((1, 1, 4, 256), float("nan"), mx.bfloat16), v], axis=2)
    ids = mx.array([[[999]]], mx.uint32)
    tail = _qsa_sdpa.block_attention(q[:, :, :1], k, v, ids, mx.array([6]), 4, 0.0625)
    np.testing.assert_array_equal(np.asarray(tail.astype(mx.float32)), 4.0)


@pytest.mark.parametrize("length", [2052, 2053, 2054, 2055])
def test_decode_visible_row_keeps_exact_block_order_and_tail(length):
    indexer = _qsa.QSAIndexer(SimpleNamespace(
        indexer_n_heads=4, indexer_head_dim=128, indexer_compress_ratio=4,
        indexer_budget=2048, hidden_size=8, rms_norm_eps=1e-6,
    ))
    mx.random.seed(length)
    q, k, v, iq, ik = [
        mx.random.normal(shape).astype(mx.bfloat16)
        for shape in ((1, 16, 1, 256), (1, 1, length, 256), (1, 1, length, 256),
                      (1, 1, 4, 128), (1, length // 4, 128))
    ]
    pos = mx.array([length - 1])
    ids, _ = _qsa._score_blocks(iq, ik, pos, 4, 512, score_fn=_qsa_score.score_blocks)
    scores = _qsa_score.score_blocks(iq, ik)
    assert mx.array_equal(ids, _qsa.select_decode_blocks(scores, 512)).item()
    reference = _qsa_sdpa.block_attention(q, k, v, ids, pos, 4, 0.0625)
    with patch.object(_qsa, "select_decode_blocks", wraps=_qsa.select_decode_blocks) as selected:
        actual = indexer._attend_blocks(q, k, v, iq, ik, length - 1, 0.0625)
        selected.assert_called_once()
        assert mx.array_equal(actual, reference).item()
        # A caller can expose an earlier query and retain future KV in storage.
        indexer._attend_blocks(q, k, v, iq, ik, length - 2, 0.0625)
        selected.assert_called_once()


def test_short_decode_rotates_main_and_index_heads_at_independent_mrope_positions():
    from mlx import nn
    from spark_mlx_llm.mrope import MultimodalRoPE
    from spark_mlx_llm.ops import _qsa_decode, _qsa_query

    mx.random.seed(64)
    rope = MultimodalRoPE(64, 10000, [11, 11, 10], interleaved=True)
    norm = nn.RMSNorm(128, eps=1e-6)
    norm.weight = mx.random.normal((128,)).astype(mx.bfloat16)
    attn = SimpleNamespace(rope=rope, indexer=SimpleNamespace(q_layernorm=norm))
    pos = mx.array([3, 4095, 16000]).reshape(3, 1, 1)
    q = mx.random.normal((1, 1, 4096)).astype(mx.bfloat16)
    projected = mx.random.normal((1, 1, 640)).astype(mx.bfloat16)
    k = mx.random.normal((1, 1, 256)).astype(mx.bfloat16)
    iq = _qsa_query.normalize_and_rotate(projected[..., :512], norm, rope, 4095, pos)
    for key in (None, k):
        expected = [rope(q.reshape(1, 16, 1, 256), pos), iq]
        if key is not None:
            expected.append(rope(key.reshape(1, 1, 1, 256), pos))
        result = _qsa_decode._rotate(attn, q, projected, pos, key)
        assert len(expected) == len(result)
        assert all(mx.array_equal(a, b).item() for a, b in zip(result, expected))


def test_decode_merge_rounds_every_bfloat16_gate_like_mlx_sigmoid():
    # Unit partials and denominator make the merge output equal to the gate.
    # Cover BF16 rounding boundaries that a short generation rarely crosses.
    heads = 2048
    partials = mx.ones((1, heads, 1, 256))
    stats = mx.ones((1, heads, 1, 2))
    for start in range(0, 2**16, heads):
        bits = mx.arange(start, start + heads).astype(mx.uint16)
        logits = bits.view(mx.bfloat16)
        merged = _qsa_sdpa._merge(True)(
            inputs=[partials, stats, logits],
            template=[("T", mx.bfloat16), ("MAX_PARTS", 1)],
            grid=(256, heads, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(heads, 256)],
            output_dtypes=[mx.bfloat16],
        )[0][:, 0]
        reference = mx.sigmoid(logits.astype(mx.float32)).astype(mx.bfloat16)
        assert mx.all((merged == reference) | (mx.isnan(merged) & mx.isnan(reference))).item()
