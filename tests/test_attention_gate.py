"""BF16 rounding, layout, masks and both KV8 bases at the attention gate."""

import mlx.core as mx
import pytest

from spark_mlx_llm.ops import _attention_gate as gate
from spark_mlx_llm.ops import (
    _gated_decode,
    _out_mlp,
    _wide_kv8_sdpa,
    _wide_kv8_short_decode,
)

pytestmark = pytest.mark.skipif(
    not _out_mlp._supported(), reason="tuned M5 Pro BF16 path"
)


def reference(a, logits):
    g = mx.sigmoid(logits.astype(mx.float32)).astype(a.dtype)
    return (a.transpose(0, 2, 1, 3) * g[..., None]).reshape(1, a.shape[2], -1)


@pytest.mark.parametrize("m", [4, 8])
def test_gated_pv_mask_and_noncontiguous_values(m):
    mx.random.seed(621)
    n = 69
    q = mx.random.normal((1, 16, m, 256)).astype(mx.bfloat16)
    k, v = [
        mx.random.normal((1, 1, n, 512)).astype(q.dtype)[..., ::2] for _ in range(2)
    ]
    logits = mx.linspace(-12, 12, m * 16).astype(q.dtype).reshape(1, m, 16)
    # Includes a fully masked row, broadcast heads and a non-aligned KV tail.
    mask = (mx.arange(n)[None, :] % 7) < mx.arange(m)[:, None]
    expected = reference(
        mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask), logits
    )
    actual = gate.gated_pv(q, k, v, logits, mask)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert mx.max(mx.abs(actual - expected)).item() <= 0.008


@pytest.mark.parametrize("n", [1024, 1025, 4097])
def test_split_decode_retains_native_bf16_rounding(n):
    mx.random.seed(104)
    q, k, v = [
        mx.random.normal(shape).astype(mx.bfloat16)
        for shape in [(1, 16, 1, 256), (1, 1, n, 256), (1, 1, n, 256)]
    ]
    logits = mx.linspace(-6, 6, 16).astype(q.dtype).reshape(1, 1, 16)
    expected = reference(
        mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625), logits
    )
    actual = _gated_decode.decode(q, k, v, logits)
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("m", [1, 4, 8])
@pytest.mark.parametrize("hadamard", [False, True])
def test_kv8_gates_after_attention_and_inverse_rotation(m, hadamard):
    mx.random.seed(437)
    n = 133
    q = mx.random.normal((1, 16, m, 256)).astype(mx.bfloat16)
    k, v = [
        mx.quantize(
            mx.random.normal((1, 1, n, 256)).astype(q.dtype), group_size=32, bits=8
        )
        for _ in range(2)
    ]
    logits = mx.linspace(-8, 8, m * 16).astype(q.dtype).reshape(1, m, 16)
    if m == 1:
        kernel, args = _wide_kv8_short_decode.decode, {}
    else:
        kernel, args = _wide_kv8_sdpa.multiquery_attention, {"causal": True}
    a = kernel(q, k, v, 0.0625, hadamard=hadamard, **args)
    gated = kernel(q, k, v, 0.0625, hadamard=hadamard, gate_logits=logits, **args)
    assert mx.array_equal(gated, reference(a, logits)).item()


def test_projection_reads_strided_heads_and_preserves_bf16_product():
    mx.random.seed(237)
    m = 8
    a = mx.random.normal((1, m, 16, 512)).astype(mx.bfloat16)[..., ::2].swapaxes(1, 2)
    x = mx.random.normal((1, m, 2560)).astype(a.dtype)
    weight = (mx.random.normal((16, 2560)) * 0.02).astype(a.dtype)
    codes = mx.random.randint(0, 2**30, shape=(2560, 512)).astype(mx.uint32)
    idx = mx.zeros((2560, 128), dtype=mx.uint16)
    coeff = mx.array([0.03125, -0.25], dtype=a.dtype).view(mx.uint32)
    tiled = _out_mlp._tile((codes, idx, coeff), False)
    expected = _out_mlp.project(reference(a, x @ weight.T), tiled)
    actual = _out_mlp.gated_project(a, x, weight, tiled)
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("rows, prefix", [(511, 0), (512, 256), (2047, 256), (2048, 0)])
def test_prefill_gated_store_including_window_and_tail(rows, prefix):
    from spark_mlx_llm.ops import _swa_prefill

    mx.random.seed(571)
    n = rows + prefix
    q = mx.random.normal((1, 16, rows, 256)).astype(mx.bfloat16)
    k, v = [mx.random.normal((1, 1, n, 256)).astype(q.dtype) for _ in range(2)]
    logits = mx.linspace(-8, 8, rows * 16).astype(q.dtype).reshape(1, rows, 16)
    window = n > 512
    if window:
        distance = mx.arange(prefix, n)[:, None] - mx.arange(n)[None]
        mask = (distance >= 0) & (distance < 512)
    else:
        mask = "causal"
    a = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
    actual = _swa_prefill.gated_prefill(q, k, v, logits, window=window)
    expected = reference(a, logits)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert mx.max(mx.abs(actual - expected)).item() <= 0.016


def test_prefill_custom_cache_mask_falls_back():
    from types import SimpleNamespace

    from spark_mlx_llm.spark3 import Attention, _KVState

    rows = 511
    x = mx.zeros((1, rows, 2560), dtype=mx.bfloat16)
    q = mx.zeros((1, 16, rows, 256), dtype=x.dtype)
    kv = mx.zeros((1, 1, rows, 256), dtype=x.dtype)
    mask = mx.broadcast_to(mx.arange(rows) % 2 == 0, (rows, rows))
    state = _KVState(kv, kv, 0, mask, object())
    att = SimpleNamespace(scale=0.0625, window_size=512, is_ced_consumer=False,
                          swa_prefill_kv_skip=True)
    att._canonical_swa_mask = lambda s: Attention._canonical_swa_mask(att, s)
    assert gate.project(att, x, q, state, None) is None
