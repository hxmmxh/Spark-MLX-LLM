"""Single-token projections for W4/G32 Spark3 QSA and its BF16 indexer."""

from functools import cache
from threading import Lock

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import KVCache

from ..mrope import MultimodalRoPE
from . import _out_mlp, _qsa_query, _qsa_score, _qsa_sdpa
from ._ffn_gate_up import _parameters, _project
from ._qsa_topk import select_decode_blocks

_lock = Lock()

_MAIN_ROPE = r"""
const uint head = threadgroup_position_in_grid.x - 4;
const uint lane = thread_index_in_simdgroup;
auto rotate = [&](const device T *in, device T *out) {
    #pragma clang fp contract(off)
    long pos = long(axes[lane]) * positions_strides[0];
    float angle = float(positions[pos]) * frequencies[lane];
    float c = metal::precise::cos(angle), s = metal::precise::sin(angle);
    float a = float(in[lane]), b = float(in[32 + lane]);
    out[lane] = T(a * c - b * s);
    out[32 + lane] = T(b * c + a * s);
    #pragma unroll
    for (uint i = 2; i < 8; ++i) out[i * 32 + lane] = in[i * 32 + lane];
};
"""


@cache
def _rotate_kernel(owner):
    # The first four SIMD groups use exactly the standalone index-Q normalization.
    index = _qsa_query._NORM + _qsa_query._ROTATE.replace(
        "ROTATION", _qsa_query._MROPE
    ).replace("CONTRACT", "#pragma clang fp contract(off)")
    main = "rotate(q + head * 256, qo + head * 256);"
    if owner:
        main = "if (head == 16) rotate(k, ko); else " + main
    return mx.fast.metal_kernel(
        name="spark_qsa_decode_rotate_" + ("owner" if owner else "consumer"),
        input_names=[
            "q",
            "projected",
            "weight",
            "eps",
            "positions",
            "axes",
            "frequencies",
        ]
        + (["k"] if owner else []),
        output_names=["qo", "output"] + (["ko"] if owner else []),
        source="if (threadgroup_position_in_grid.x < 4) {\n"
        + index
        + "\nreturn;\n}\n"
        + _MAIN_ROPE
        + main,
        ensure_row_contiguous=False,
    )


def _rotate(attn, q, projected, positions, k=None):
    norm = attn.indexer.q_layernorm
    inputs = [
        q,
        projected,
        norm.weight,
        norm.eps,
        positions,
        attn.rope._axes,
        attn.rope._frequencies,
    ]
    shapes = [(1, 16, 1, 256), (1, 1, 4, 128)]
    if k is not None:
        inputs.append(k)
        shapes.append((1, 1, 1, 256))
    return _rotate_kernel(k is not None)(
        inputs=inputs,
        template=[("T", q.dtype)],
        grid=(32 * (20 + int(k is not None)), 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=shapes,
        output_dtypes=[q.dtype] * len(shapes),
    )


def _packed_projections(attn):
    low = getattr(attn, "q_down_proj", None)
    modules = (low,) if attn.is_ced_consumer else (low, attn.k_proj, attn.v_proj)
    widths = (1024,) if attn.is_ced_consumer else (1024, 256, 256)
    for module, width in zip(modules, widths):
        if not (
            type(module) is nn.QuantizedLinear
            and module.mode == "affine"
            and (module.bits, module.group_size) == (4, 32)
            and "bias" not in module
            and module.weight.shape == (width, 320)
            and module.weight.dtype == mx.uint32
            and module.biases is not None
            and module.scales.dtype == module.biases.dtype == mx.bfloat16
        ):
            return None
    index = attn.indexer.index_qk_proj
    gate = attn.g_proj
    if not (
        type(index) is nn.Linear
        and type(gate) is nn.Linear
        and "bias" not in index
        and "bias" not in gate
        and index.weight.shape == (640, 2560)
        and gate.weight.shape == (16, 2560)
        and index.weight.dtype == gate.weight.dtype == mx.bfloat16
    ):
        return None
    parameters = [_parameters(module) for module in modules]
    sources = (
        index.weight,
        *(array for p in parameters for array in p[:3]),
    )
    with _lock:
        cached = getattr(attn, "_qsa_decode_weights", None)
        if cached is not None and all(a is b for a, b in zip(cached[0], sources)):
            return cached[1]
        quant = parameters[0]
        if len(parameters) > 1:
            arrays = tuple(mx.concatenate([p[i] for p in parameters]) for i in range(3))
            quant = (*arrays, *quant[3:])
        index_rows = index.weight[:512] if attn.is_ced_consumer else index.weight
        mx.eval(*quant[:3])
        packed = quant, index_rows
        object.__setattr__(attn, "_qsa_decode_weights", (sources, packed))
        return packed


def short_context(offset):
    # Cover 2K–16K prompts and up to 1K more tokens at the 16K point.
    return type(offset) is int and 2048 <= offset + 1 <= 17 * 1024


def try_decode(attn, x, cache, shared, positions, index_cache, out_weights):
    """Return projected attention and its CED state for the matched short decode."""
    from ..spark3 import _KVState

    index = attn.indexer
    owner = not attn.is_ced_consumer
    if not owner and (
        shared is None or shared.mask is not None or shared.index_keys is None
    ):
        return None
    main_cache = cache if owner else shared.cache
    if type(main_cache) is not KVCache or (owner and index_cache is None):
        return None
    offset = cache.offset if owner else shared.offset
    if not (
        type(offset) is int
        and 2052 <= offset + 1 <= 17 * 1024
        and x.shape == (1, 1, 2560)
        and x.dtype == mx.bfloat16
        and not attn.training
        and attn.headwise_attn_output_gate
        and index.use_block_attention
        and not index.training
        and mx.default_device() == mx.gpu
        and attn.scale == 0.0625
        and (attn.n_heads, attn.n_kv_heads, attn.head_dim) == (16, 1, 256)
        and (index.n_heads, index.head_dim, index.ratio, index.block_budget)
        == (4, 128, 4, 512)
        and type(attn.rope) is MultimodalRoPE
        and attn.rope.dims == 64
        and positions is not None
        and positions.shape == (3, 1, 1)
        and positions.dtype == mx.int32
        and index.q_layernorm.weight.dtype == mx.bfloat16
    ):
        return None
    if owner and (
        cache.keys is None
        or cache.values is None
        or cache.keys.dtype != mx.bfloat16
        or cache.values.dtype != mx.bfloat16
        or cache.keys.shape[:2] != (1, 1)
        or cache.keys.shape[-1] != 256
        or cache.keys.shape != cache.values.shape
    ):
        return None
    if not owner and (
        shared.keys.shape != (1, 1, offset + 1, 256)
        or shared.values.shape != shared.keys.shape
        or shared.keys.dtype != mx.bfloat16
        or shared.values.dtype != mx.bfloat16
        or shared.index_keys.shape != (1, (offset + 1) // 4, 128)
    ):
        return None
    packed = _packed_projections(attn)
    if packed is None:
        return None
    qkv = _project(x, packed[0])
    q = attn.q_up_proj(attn.q_down_layernorm(qkv[..., :1024]))
    if q.shape != (1, 1, 4096) or q.dtype != mx.bfloat16:
        return None
    projected = x @ packed[1].T
    # MLX selects a different GEMV reduction when gate and index rows are joined.
    gates = attn.g_proj(x)
    if owner:
        q, iq, k = _rotate(attn, q, projected, positions, qkv[..., 1024:1280])
        ik = index.append_keys(
            projected[..., 512:], attn.rope, offset, positions, index_cache
        )
        k, v = cache.update_and_fetch(k, qkv[..., 1280:].reshape(1, 1, 1, 256))
        state = _KVState(k, v, offset, None, cache, ik)
    else:
        q, iq = _rotate(attn, q, projected, positions)
        state = shared
    scores = _qsa_score.score_blocks(iq, state.index_keys)
    ids = select_decode_blocks(scores, 512)
    gated = _qsa_sdpa.block_attention(
        q, state.keys, state.values, ids, None, 4, attn.scale, gates=gates
    )
    return _out_mlp.project(gated.reshape(1, 1, 4096), out_weights), state
