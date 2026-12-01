"""Numerical and cache checks for Spark3, including an independent NumPy model."""

import math
from dataclasses import asdict

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    RotatingKVCache,
    load_prompt_cache,
    save_prompt_cache,
)
from mlx_lm.utils import quantize_model

from spark_mlx_llm import spark3
from spark_mlx_llm.dspark.cache import cache_arrays
from spark_mlx_llm.kv_cache import make_prompt_cache
from spark_mlx_llm.spark3 import Model, ModelArgs


def make_args(**overrides):
    config = {
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 12,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": 32,
        "sliding_window": 4,
        "q_lora_rank": 8,
        "kv_source_layer_ids": 3,
        "rope_parameters": {
            "sliding_attention": {"rope_theta": 10000, "partial_rotary_factor": 1.0},
            "full_attention": {"rope_theta": 10000, "partial_rotary_factor": 0.5},
        },
    }
    config.update(overrides)
    return ModelArgs(**config)


def test_short_decode_auto_config_and_explicit_override():
    config = dict(
        hidden_size=2560, intermediate_size=10240, num_attention_heads=16,
        num_key_value_heads=1, q_lora_rank=1024, head_dim=256,
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
            "sliding_attention": {"partial_rotary_factor": 1.0, "mrope_section": [43, 43, 42]},
        },
    )
    assert make_args(**config).tuned_out_mlp is False
    config.update(indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
                  indexer_budget=2048, indexer_compress_ratio=4)
    assert make_args(**config).tuned_out_mlp is False
    assert make_args(**config, qsa_block_attention=True).tuned_out_mlp == "short_qsa"
    assert make_args(**config, qsa_block_attention=True, tuned_out_mlp=False).tuned_out_mlp is False


def test_decode_only_out_mlp_routes_single_request_token(monkeypatch):
    block = spark3.TransformerBlock(make_args(tuned_out_mlp="decode"), 0).eval()
    shapes = []

    def observe(block, x):
        shapes.append(x.shape)
        return None

    monkeypatch.setattr(spark3._out_mlp, "prepare", observe)
    for shape in ((1, 8, 16), (2, 1, 16), (1, 1, 16)):
        block(mx.zeros(shape))
    assert shapes == [(1, 1, 16)]
    with pytest.raises(ValueError, match="tuned_out_mlp"):
        make_args(tuned_out_mlp="prefill")


@pytest.fixture(params=["cpu", "metal"])
def device(request):
    if request.param == "metal" and not mx.metal.is_available():
        pytest.skip("Metal is unavailable")
    previous = mx.default_device()
    mx.set_default_device(mx.cpu if request.param == "cpu" else mx.gpu)
    yield request.param
    mx.set_default_device(previous)


def numpy_reference(model, tokens):
    """Explicit FP64 RMSNorm/RoPE/softmax/GEGLU, without MLX attention helpers."""
    args = model.args
    weights = {
        name: np.array(value.astype(mx.float32), copy=True).astype(np.float64)
        for name, value in tree_flatten(model.parameters())
    }

    def linear(x, name):
        return x @ weights[name + ".weight"].T

    def norm(x, name):
        return (
            x
            / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + args.rms_norm_eps)
            * weights[name + ".weight"]
        )

    def rope(x, params):
        dims = int(args.head_dim * params["partial_rotary_factor"])
        angles = np.arange(x.shape[2])[:, None] / (
            params["rope_theta"] ** (np.arange(0, dims, 2) / dims)
        )
        cos, sin = np.cos(angles), np.sin(angles)
        a, b = x[..., : dims // 2], x[..., dims // 2 : dims]
        return np.concatenate([a * cos - b * sin, a * sin + b * cos, x[..., dims:]], -1)

    x = weights["model.embedding.weight"][np.asarray(tokens)]
    batch, length, _ = x.shape
    positions = np.arange(length)
    causal = positions[:, None] >= positions[None]
    shared = None
    for i, layer_type in enumerate(args.layer_types):
        prefix = f"model.layers.{i}"
        attn = prefix + ".self_attn"
        h = norm(x, prefix + ".input_layernorm")
        q = linear(
            norm(linear(h, attn + ".q_down_proj"), attn + ".q_down_layernorm"),
            attn + ".q_up_proj",
        )
        q = q.reshape(batch, length, args.num_attention_heads, args.head_dim)
        q = rope(q.transpose(0, 2, 1, 3), args.rope_parameters[layer_type])
        if args.is_ced_consumer(i):
            k, v = shared
        else:
            shape = (batch, length, args.num_key_value_heads, args.head_dim)
            k = linear(h, attn + ".k_proj").reshape(shape).transpose(0, 2, 1, 3)
            v = linear(h, attn + ".v_proj").reshape(shape).transpose(0, 2, 1, 3)
            k = rope(k, args.rope_parameters[layer_type])
        if i == args.kv_source_layer_ids:
            shared = k, v
        repeats = args.num_attention_heads // args.num_key_value_heads
        k, v = np.repeat(k, repeats, axis=1), np.repeat(v, repeats, axis=1)
        scores = (q @ k.swapaxes(-1, -2)) / math.sqrt(args.head_dim)
        mask = causal
        if layer_type == "sliding_attention":
            mask = causal & (positions[:, None] - positions[None] < args.sliding_window)
        scores = np.where(mask, scores, -np.inf)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        out = (probs @ v).transpose(0, 2, 1, 3)
        if args.headwise_attn_output_gate:
            gates = 1 / (1 + np.exp(-linear(h, attn + ".g_proj")))
            out *= gates[..., None]
        x = x + linear(out.reshape(batch, length, -1), attn + ".out_proj")
        h = norm(x, prefix + ".post_attention_layernorm")
        gate = linear(h, prefix + ".mlp.gate_proj")
        gelu = gate * (1 + np.vectorize(math.erf)(gate / math.sqrt(2))) / 2
        x = x + linear(
            gelu * linear(h, prefix + ".mlp.up_proj"), prefix + ".mlp.down_proj"
        )
    h = norm(x, "model.norm")
    return linear(h, "model.embedding" if args.tie_word_embeddings else "lm_head")


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"kv_source_layer_ids": None},
        {"headwise_attn_output_gate": False},
        {"tie_word_embeddings": True, "num_key_value_heads": 2},
    ],
)
def test_forward_matches_independent_numpy_reference(overrides, device):
    mx.random.seed(17)
    model = Model(make_args(**overrides))
    tokens = mx.array([[1, 2, 3, 4, 5, 6], [3, 1, 6, 2, 4, 7]])
    actual = model(tokens)
    mx.eval(actual)
    actual, expected = np.array(actual), numpy_reference(model, tokens)
    if device == "cpu":
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    else:
        # This Metal runtime's FP32 matmul differs from CPU BLAS by ~1e-3
        # on these small shapes. Keep the strict FP64 check on CPU and bound
        # both normalized and worst-case error for the 12-layer GPU forward.
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.005
        assert np.max(np.abs(actual - expected)) < 0.05


@pytest.mark.parametrize("chunks", [[1] * 15, [2, 7, 1, 5], [9, 4, 2]])
def test_cached_chunks_match_full_forward_across_swa_wrap(chunks, device):
    mx.random.seed(42)
    model = Model(make_args())
    tokens = mx.array([[i % 31 for i in range(15)]])
    expected = model(tokens)
    caches = model.make_cache()
    outputs = []
    start = 0
    for length in chunks:
        output = model(tokens[:, start : start + length], cache=caches)
        mx.eval(output)
        outputs.append(output)
        start += length
    actual = mx.concatenate(outputs, axis=1)
    tolerance = 3e-5 if device == "cpu" else 1e-2
    np.testing.assert_allclose(
        np.array(actual), np.array(expected), atol=tolerance, rtol=tolerance
    )
    # Shared consumers do not advance the owner a second time.
    assert all(c.offset == 15 for c in caches)
    assert len({id(c) for c in caches}) == len(caches)


def test_real_layer_schedule_omits_only_five_consumer_projections_and_caches():
    model = Model(make_args(num_hidden_layers=40, kv_source_layer_ids=19))
    consumers = [
        i for i, layer in enumerate(model.layers) if layer.self_attn.is_ced_consumer
    ]
    assert consumers == [23, 27, 31, 35, 39]
    assert len(model.make_cache()) == 35
    params = dict(tree_flatten(model.parameters()))
    assert params["model.layers.19.self_attn.q_down_proj.weight"].shape == (8, 16)
    assert params["model.layers.19.self_attn.q_up_proj.weight"].shape == (32, 8)
    assert params["model.layers.19.self_attn.out_proj.weight"].shape == (16, 32)
    assert params["lm_head.weight"].shape == (32, 16)
    for i in range(40):
        assert (f"model.layers.{i}.self_attn.k_proj.weight" in params) == (
            i not in consumers
        )
        assert (f"model.layers.{i}.self_attn.v_proj.weight" in params) == (
            i not in consumers
        )


def test_ced_is_causal():
    model = Model(make_args())
    a = model(mx.array([[1, 2, 3, 4, 5, 6]]))
    b = model(mx.array([[1, 2, 3, 9, 8, 7]]))
    np.testing.assert_allclose(np.array(a[:, :3]), np.array(b[:, :3]), atol=1e-6)


def test_native_cache_save_and_reload_preserve_ced(tmp_path):
    model = Model(make_args())
    caches = model.make_cache()
    mx.eval(model(mx.array([[1, 2, 3, 4, 5, 6]]), cache=caches))
    path = str(tmp_path / "cache.safetensors")
    save_prompt_cache(path, caches)
    restored = load_prompt_cache(path)
    a = model(mx.array([[7, 8]]), cache=caches)
    b = model(mx.array([[7, 8]]), cache=restored)
    np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-6)


def test_sanitize_accepts_old_consumer_kv_but_keeps_owner_weights_strict():
    model = Model(make_args())
    weights = dict(tree_flatten(model.parameters()))
    weights["model.embed_tokens.weight"] = weights.pop("model.embedding.weight")
    weights["model.layers.7.self_attn.k_proj.weight"] = mx.zeros((8, 16))
    weights["model.layers.7.self_attn.v_proj.weight"] = mx.zeros((8, 16))
    weights["draft_model.fc.weight"] = mx.zeros((8, 8))
    weights["draft_model.layers.0.self_attn.q_k_v_proj.weight"] = mx.zeros((32, 16))
    weights["model.layers.0.self_attn.rotary_emb.inv_freq"] = mx.zeros((4,))
    sanitized = model.sanitize(weights)
    model.load_weights(list(sanitized.items()), strict=True)
    sanitized.pop("model.layers.3.self_attn.k_proj.weight")
    with pytest.raises(ValueError, match="Missing"):
        model.load_weights(list(sanitized.items()), strict=True)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"out_mlp_layout": "unknown"}, "out_mlp_layout"),
        ({"q_lora_rank": None}, "q_lora_rank"),
        ({"q_lora_rank": True}, "q_lora_rank"),
        ({"q_lora_rank": 0}, "q_lora_rank"),
        ({"kv_source_layer_ids": 0}, "producer"),
        ({"kv_source_layer_ids": 12}, "zero-based"),
        ({"kv_source_layer_ids": True}, "zero-based"),
        ({"ced_prefill_keep_tokens": 3}, "SWA window"),
        ({"ced_prefill_keep_tokens": True}, "SWA window"),
        ({"ced_prefill_keep_tokens": 4, "kv_source_layer_ids": None}, "CED producer"),
        ({"layer_types": ["qwen_sparse_attention"] * 12}, "Unsupported"),
        ({"num_key_value_heads": 3}, "divisible"),
        ({"layer_types": ["full_attention"]}, "length"),
    ],
)
def test_invalid_or_unsupported_config_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        make_args(**overrides)


@pytest.mark.skipif(not spark3._out_mlp._supported(), reason="Requires the M5 Pro W4 kernel")
@pytest.mark.parametrize("m", [4, 8])
def test_shared_w4_reads_each_row_and_group(m):
    n, k = 2560, 2560
    rng = np.random.default_rng(271)
    codes = mx.array(rng.integers(0, 2**32, (n, k // 8), dtype=np.uint32))
    groups = np.arange(k // 32)
    pair = (np.arange(n)[:, None] + groups) % 4
    scales = mx.array((pair + 1) / 4, dtype=mx.bfloat16)
    biases = mx.array(-pair - 3, dtype=mx.bfloat16)
    values = np.zeros((m, k), dtype=np.float32)
    for row in range(m):
        positions = 32 * groups + (3 * groups + row) % 32
        values[row, positions] = np.where((groups + row) % 3, 1, -1)
    x = mx.array(values, dtype=mx.bfloat16).reshape(2, m // 2, k)
    residual = mx.ones((2, m // 2, n), mx.bfloat16)
    weights = spark3._out_mlp._encode((codes, scales, biases))
    expected = mx.quantized_matmul(x, codes, scales, biases, group_size=32, bits=4)
    actual = spark3._out_mlp.project(x, weights, residual=residual)
    assert mx.array_equal(actual, expected + residual).item()


def test_tail_prefill_defaults_to_window_with_ced_consumers():
    assert make_args().ced_prefill_keep_tokens == 4
    assert make_args(kv_source_layer_ids=None).ced_prefill_keep_tokens is None
    assert make_args(kv_source_layer_ids=11).ced_prefill_keep_tokens is None
    assert make_args(ced_prefill_keep_tokens=None).ced_prefill_keep_tokens is None


def test_tail_prefill_matches_explicit_cropped_reference(device):
    mx.random.seed(17)
    # The explicit mask and additional RoPE in the reference can round
    # differently on Metal for these small FP32 shapes.
    tolerance = 1e-5 if device == "cpu" else 3e-3
    model = Model(make_args(ced_prefill_keep_tokens=4))
    original, tail = model.make_cache(), model.make_cache()
    prefix = mx.array([[1, 2, 3, 4, 5]])
    block = mx.array([[6, 7, 8, 9, 10, 11, 12]])
    mx.eval(model(prefix, cache=original), model(prefix, cache=tail))

    actual = model.model(block, cache=tail, prefill_keep_tokens=4)
    hidden = model.model.embedding(block)
    owners = iter(zip(original, tail, strict=True))
    for layer in model.layers[:4]:
        old, new = next(owners)
        hidden, donor = layer(hidden, cache=old)
        for expected, cropped in zip(old.state, new.state, strict=True):
            np.testing.assert_array_equal(np.array(cropped), np.array(expected))

    hidden = hidden[:, -4:]
    mask = mx.arange(12)[None, :] <= mx.arange(8, 12)[:, None]
    donor = donor._replace(offset=8, mask=mask)
    for layer in model.layers[4:]:
        if layer.is_sliding:
            hidden, state = layer(hidden)
            _, new = next(owners)
            assert new.offset == 12 and new.keys.shape[2] == 4
            # Both Q and K were rotated from zero in the reference layer.
            # Rotate the stored K once more to compare its absolute phase.
            rows = state.keys.transpose(0, 2, 1, 3).reshape(4, 1, 1, 8)
            keys = layer.self_attn.rope(rows, offset=8).reshape(1, 1, 4, 8)
            np.testing.assert_allclose(np.array(new.keys), np.array(keys), atol=tolerance)
            np.testing.assert_allclose(np.array(new.values), np.array(state.values), atol=tolerance)
        else:
            hidden, _ = layer(hidden, shared_kv=donor)
    np.testing.assert_allclose(np.array(actual), np.array(model.model.norm(hidden)), atol=tolerance)

    late_caches = tail[4:]
    prior_keys = [np.array(cache.keys[..., -2:, :]) for cache in late_caches]
    model.prefill_cache(mx.array([[13, 14]]), tail)
    for cache, expected in zip(late_caches, prior_keys, strict=True):
        np.testing.assert_array_equal(np.array(cache.keys[..., :2, :]), expected)

    mx.eval(model(mx.array([[15]]), cache=tail))
    assert all(cache.offset == 15 for cache in tail)
    assert all(cache.keys.shape[2] == 4 for cache in late_caches)


def test_tail_prefill_short_chunks_preserve_contiguous_swa_prefix(device):
    model = Model(make_args(ced_prefill_keep_tokens=4))
    original, tail = model.make_cache(), model.make_cache()
    for chunk in ([[1, 2]], [[3, 4]]):
        inputs = mx.array(chunk)
        assert model(inputs, cache=original).shape[1] == 2
        model.prefill_cache(inputs, tail)

    inputs = mx.array([[5]])
    expected, actual = model(inputs, cache=original), model(inputs, cache=tail)
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-6)


@pytest.mark.parametrize(
    ("chunk_size", "prompt_length", "expected_start"),
    [(6, 19, 12), (6, 17, 12), (6, 16, 6), (6, 14, 6), (3, 16, 0)],
)
def test_deferring_tail_prefill_preserves_final_logits_and_kv(
    chunk_size, prompt_length, expected_start, device,
):
    model = Model(make_args())
    original, deferred = model.make_cache(), model.make_cache()
    inputs = mx.arange(1, prompt_length + 3)[None]
    first_tail = model.prefill_skip_tail_before(prompt_length, chunk_size)
    assert first_tail == expected_start
    for start in range(0, prompt_length - 1, chunk_size):
        block = inputs[:, start : min(start + chunk_size, prompt_length - 1)]
        model.prefill_cache(block, original)
        mx.eval(cache_arrays(original))
        active = model.prefill_cache(block, deferred, prefix_only=start < first_tail)
        if active is not None:
            assert len(active) == model.args.kv_source_layer_ids + 1
        mx.eval(cache_arrays(deferred if active is None else active))

    for i in range(prompt_length - 1, prompt_length + 2):
        token = inputs[:, i : i + 1]
        expected = model(token, cache=original)
        actual = model(token, cache=deferred)
        np.testing.assert_array_equal(np.array(actual), np.array(expected))
        assert [cache.meta_state for cache in deferred] == [cache.meta_state for cache in original]
        for expected_kv, actual_kv in zip(cache_arrays(original), cache_arrays(deferred), strict=True):
            assert mx.array_equal(actual_kv, expected_kv).item()


def test_cache_length_is_validated():
    model = Model(make_args())
    with pytest.raises(ValueError, match="owner cache entries"):
        model(mx.array([[1]]), cache=[None] * 12)


def test_input_embeddings_follow_the_same_path():
    model = Model(make_args())
    tokens = mx.array([[1, 2, 3]])
    expected = model(tokens)
    actual = model(None, input_embeddings=model.model.embedding(tokens))
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-6)


def test_left_padded_batch_prefill_and_decode_match_individual_requests(device):
    model = Model(make_args())
    padding = [2, 0]
    caches = [
        BatchRotatingKVCache(model.args.sliding_window, padding)
        if model.layers[i].is_sliding
        else BatchKVCache(padding)
        for i in model.model.cache_layer_ids
    ]
    batch = model(mx.array([[0, 0, 1, 2, 3], [4, 5, 6, 7, 8]]), cache=caches)
    expected = mx.concatenate(
        [
            model(mx.array([[1, 2, 3]]))[:, -1:],
            model(mx.array([[4, 5, 6, 7, 8]]))[:, -1:],
        ],
        axis=0,
    )
    tolerance = 3e-5 if device == "cpu" else 1e-2
    np.testing.assert_allclose(
        np.array(batch[:, -1:]), np.array(expected), atol=tolerance, rtol=tolerance
    )
    decoded = model(mx.array([[9], [10]]), cache=caches)
    expected = mx.concatenate(
        [
            model(mx.array([[1, 2, 3, 9]]))[:, -1:],
            model(mx.array([[4, 5, 6, 7, 8, 10]]))[:, -1:],
        ],
        axis=0,
    )
    np.testing.assert_allclose(
        np.array(decoded), np.array(expected), atol=tolerance, rtol=tolerance
    )


def test_forward_and_loading_do_not_call_spark2_5(monkeypatch):
    from spark_mlx_llm import spark2_5

    def forbidden(*args, **kwargs):
        raise AssertionError("Spark3 called a Spark2_5 model implementation")

    for name in ("Model", "TransformerBlock", "MLP", "Attention"):
        monkeypatch.setattr(getattr(spark2_5, name), "__call__", forbidden)
    monkeypatch.setattr(spark2_5.Model, "sanitize", forbidden)
    monkeypatch.setattr(spark2_5.Model, "load_weights", forbidden)
    model = Model(make_args())
    weights = model.sanitize(dict(tree_flatten(model.parameters())))
    model.load_weights(list(weights.items()))
    logits = model(mx.array([[1, 2, 3]]), cache=model.make_cache())
    assert logits.shape == (1, 3, 32)
    assert bool(mx.all(mx.isfinite(logits)))


def test_w8a8_configuration_falls_back_to_native_mlx_weights(monkeypatch, device):
    monkeypatch.setattr(spark3, "_w8a8_operation", lambda: None)
    args = make_args(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        head_dim=16,
        q_lora_rank=32,
        quantization_config={
            "model.layers.0.self_attn.out_proj": {
                "bits": 8,
                "mode": "affine",
                "input_activations": {
                    "num_bits": 8,
                    "type": "int",
                    "strategy": "token",
                    "symmetric": True,
                    "dynamic": True,
                },
            },
        },
    )
    model = Model(args)
    assert type(model.layers[0].self_attn.out_proj) is spark3._W8A8OutputProjection
    model, _ = quantize_model(model, asdict(args), group_size=32, bits=8)
    assert type(model.layers[0].self_attn.out_proj) is spark3.nn.QuantizedLinear
    tokens = mx.array([[1, 2, 3, 4, 5, 6]])
    full = model(tokens)
    caches = model.make_cache()
    cached = mx.concatenate(
        [
            model(tokens[:, :3], cache=caches),
            model(tokens[:, 3:], cache=caches),
        ],
        axis=1,
    )
    tolerance = 3e-5 if device == "cpu" else 1e-2
    np.testing.assert_allclose(
        np.array(full), np.array(cached), atol=tolerance, rtol=tolerance
    )


def test_swa_prefill_defaults_to_skip_with_a_chronological_window(monkeypatch):
    model = Model(make_args(sliding_window=512))
    swa = model.layers[0].self_attn
    full = model.layers[3].self_attn
    q = mx.zeros((1, 4, 16, 8))
    k = mx.zeros((1, 1, 16, 8))
    v = mx.zeros(k.shape)
    rolling = RotatingKVCache(max_size=512, keep=0)
    mask = mx.zeros((16, 16), dtype=mx.bool_)
    state = spark3._KVState(k, v, 0, mask, rolling)
    calls = []

    def skip_tiles(query, keys, values):
        calls.append((query, keys, values))
        return query

    monkeypatch.setattr(spark3._swa_prefill, "try_prefill", skip_tiles)
    assert swa._try_swa_prefill(q, state) is q
    model.set_swa_prefill_kv_skip(False)
    assert swa._try_swa_prefill(q, state) is None
    model.set_swa_prefill_kv_skip(True)
    assert swa._try_swa_prefill(q, state) is q
    assert swa._try_swa_prefill(q, state._replace(cache=None)) is q
    mixed_cache = make_prompt_cache(model)[0]
    assert swa._try_swa_prefill(q, state._replace(cache=mixed_cache)) is q
    assert swa._try_swa_prefill(q, state._replace(mask="causal")) is None
    assert swa._try_swa_prefill(q, state._replace(
        cache=RotatingKVCache(max_size=512, keep=1),
    )) is None
    assert full._try_swa_prefill(q, state) is None
    model.set_swa_prefill_kv_skip(False)
    assert swa._try_swa_prefill(q, state) is None
    assert len(calls) == 4


def test_w4_gate_up_packs_small_ffn_rows_and_refreshes_weights(device, monkeypatch):
    model = Model(make_args(hidden_size=64, intermediate_size=128)).eval()
    model.set_dtype(mx.bfloat16)
    block = model.layers[0]
    mlp = block.mlp
    spark3.nn.quantize(mlp, group_size=32, bits=4)
    norm = block.post_attention_layernorm
    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    fused = spark3._fused_ffn
    calls = []

    def record(x, attention, norm_weight, gate_args, up_args, down_args, eps):
        calls.append(up_args is None)
        return fused(x, attention, norm_weight, gate_args, up_args, down_args, eps)

    monkeypatch.setattr(spark3, "_fused_ffn", record)
    # Exercise the routing logic on the CPU as well. MLX still executes the
    # reference and candidate operations on the selected test device.
    if device == "cpu":
        monkeypatch.setattr(mx.metal, "is_available", lambda: True)
        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)

    cases = (
        (1, 1, True), (1, 4, True), (1, 8, True),
        (2, 2, True), (1, 2, False), (1, 16, False),
    )
    for batch, length, packed in cases:
        shape = (batch, length, 64)
        x, attention = (mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2))
        expected = fused(
            x, attention, norm.weight,
            spark3._quantized_linear_args(gate),
            spark3._quantized_linear_args(up),
            spark3._quantized_linear_args(down), norm.eps,
        )
        result = block._ffn(x, attention)
        assert calls[-1] is packed
        assert mx.array_equal(expected, result).item()

    original = spark3._packed_w4_gate_up(mlp)
    assert spark3._packed_w4_gate_up(mlp) is original
    changed = gate.scales * 2
    object.__setattr__(block, "_out_mlp_cache", (original, None, None))
    object.__setattr__(block, "_out_mlp_prefill_cache", (original, ()))
    model.load_weights([("model.layers.0.mlp.gate_proj.scales", changed)], strict=False)
    assert not hasattr(block, "_out_mlp_cache")
    assert not hasattr(block, "_out_mlp_prefill_cache")
    assert not hasattr(mlp, "_packed_gate_up")
    rebuilt = spark3._packed_w4_gate_up(mlp)
    assert rebuilt is not original
    assert mx.array_equal(rebuilt[1][: changed.shape[0]], changed).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is unavailable")
@pytest.mark.parametrize("stride", [1, 2])
def test_m1_residual_rms_matches_native_bf16_rounding(stride):
    shape = (1, 1, 2560)
    keys = mx.random.split(mx.random.key(20261130), 3)
    with mx.stream(mx.gpu):
        x, attention = (
            mx.random.normal((1, 1, 2560 * stride), key=key).astype(mx.bfloat16)[
                ..., ::stride
            ]
            for key in keys[:2]
        )
        norm_weight = (0.75 + mx.random.uniform(shape=(2560,), key=keys[2])).astype(
            mx.bfloat16
        )
        residual, normalized = spark3.add_rms(
            x, attention, norm_weight, native_rounding=True
        )
        expected_residual = x + attention
        expected_normalized = mx.fast.rms_norm(expected_residual, norm_weight, 1e-6)
        assert residual.shape == normalized.shape == shape
        assert mx.array_equal(residual, expected_residual).item()
        assert mx.array_equal(normalized, expected_normalized).item()


@pytest.mark.skipif(not spark3._out_mlp._supported(), reason="requires the tuned M5 Pro backend")
def test_coefficient_table_preserves_bit_patterns():
    rng = np.random.default_rng(413)
    palette = rng.integers(0, 2**32, 4096, dtype=np.uint32)
    palette[:4] = [0, 0x80008000, 0xffffffff, 0xffff0000]
    keys = np.tile(palette, 8).reshape(256, 128)
    rng.shuffle(keys, axis=0)
    with mx.stream(mx.gpu):
        scales = mx.array((keys & 0xffff).astype(np.uint16)).view(mx.bfloat16)
        biases = mx.array((keys >> 16).astype(np.uint16)).view(mx.bfloat16)
        _, indices, table = spark3._out_mlp._encode((None, scales, biases))
        np.testing.assert_array_equal(np.asarray(table[indices]), keys)


@pytest.mark.skipif(not spark3._out_mlp._supported(), reason="requires the tuned M5 Pro backend")
def test_full_coefficient_table_falls_back():
    with mx.stream(mx.gpu):
        scales = mx.arange(32768, dtype=mx.uint16).view(mx.bfloat16)
        biases = mx.zeros(scales.shape, dtype=mx.bfloat16)
        assert spark3._out_mlp._encode((None, scales, biases)) is None

@pytest.mark.skipif(not spark3._out_mlp._supported(), reason="requires the tuned M5 Pro backend")
@pytest.mark.parametrize("m", [511, 2047])
def test_prefill_fused_gate_tail_with_strided_input(m):
    from spark_mlx_llm.ops import _out_mlp_prefill as prefill

    with mx.stream(mx.gpu):
        keys = mx.random.split(mx.random.key(512), 3)
        x = mx.random.normal((1, m, 128), key=keys[0]).astype(mx.bfloat16)[..., ::2]
        gate, up = (
            mx.quantize(mx.random.normal((10240, 64), key=k).astype(mx.bfloat16),
                        group_size=32, bits=4)
            for k in keys[1:]
        )
        g, u = (mx.quantized_matmul(x, *w, group_size=32, bits=4) for w in (gate, up))
        expected = spark3.nn.gelu(g) * u
        combined = [mx.concatenate(parts) for parts in zip(gate, up)]
        for weights in (prefill.pack(combined, True), tuple(combined)):
            actual = prefill.project(x, weights, paired=True, residual=None)
            assert actual.shape == (1, m, 10240)
            assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()


@pytest.mark.skipif(not spark3._out_mlp._supported(), reason="requires the tuned M5 Pro backend")
def test_long_prefill_gelu_table_covers_bf16_inputs():
    from spark_mlx_llm.ops import _out_mlp_prefill as prefill

    with mx.stream(mx.gpu):
        gate = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16).view(mx.bfloat16)
        expected = spark3.nn.gelu(gate)
        actual = prefill.gelu_table(gate)
        same_bits = actual.view(mx.uint16) == expected.view(mx.uint16)
        assert mx.all(same_bits | (mx.isnan(actual) & mx.isnan(expected))).item()
