"""Gated attention writeback for the tuned GQA16/D256, B=1 text path."""

from functools import cache

import mlx.core as mx

from ..kv_cache import HadamardQuantizedKVCache
from . import (
    _gated_decode,
    _out_mlp,
    _out_mlp_prefill,
    _swa_decode,
    _swa_prefill,
    _wide_kv8_prefill,
    _wide_kv8_sdpa,
    _wide_kv8_short_decode,
)
from ._head_gate import _GATE
from ._metal_mma import WIDE_MMA32
from .sdpa import _supports_int8_shape

# Each threadgroup computes 16 rows of P times 32 columns of V. SIMD groups
# split the history, then reduce in FP32 before the two BF16 rounding points.
_PV = r"""
const uint lane = thread_index_in_simdgroup;
const uint split = simdgroup_index_in_threadgroup;
const uint row_base = threadgroup_position_in_grid.y * 16;
const uint col_base = threadgroup_position_in_grid.x * 32;
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const uint length = values_shape[2];
Frag<float> c0(0.f), c1(0.f);
for (uint base = split * 32; base < length; base += SPLITS * 32) {
    Frag<bfloat16_t> p0, p1, v00, v01, v10, v11;
    for (uint e = 0; e < 8; ++e) {
        uint r = fm + 8 * (e / 4), f = fn + e % 4;
        uint row = row_base + r;
        uint offset = (row / M) * probs_strides[1] + (row % M) * probs_strides[2];
        p0[e] = base + f < length ? probs[offset + base + f] : bfloat16_t(0);
        p1[e] = base + 16 + f < length ? probs[offset + base + 16 + f] : bfloat16_t(0);
        uint t0 = min(base + r, length - 1) * values_strides[2] + col_base + f;
        uint t1 = min(base + 16 + r, length - 1) * values_strides[2] + col_base + f;
        v00[e] = values[t0]; v01[e] = values[t0 + 16];
        v10[e] = values[t1]; v11[e] = values[t1 + 16];
    }
    wide_mma32<bfloat16_t, false>(c0, c1, p0, p1, v00, v01, v10, v11);
}
threadgroup float partials[SPLITS * 512];
for (uint e = 0; e < 8; ++e) {
    uint index = split * 512 + (fm + 8 * (e / 4)) * 32 + fn + e % 4;
    partials[index] = c0[e];
    partials[index + 16] = c1[e];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = split * 32 + lane; i < 512; i += SPLITS * 32) {
    uint row = row_base + i / 32, head = row / M, token = row % M;
    float value = partials[i];
    for (uint s = 1; s < SPLITS; ++s) value += partials[s * 512 + i];
    uint out_row = token * 16 + head;
    out[out_row * 256 + col_base + i % 32] =
        bfloat16_t(float(bfloat16_t(value)) * float(head_gate(gates[out_row])));
}
"""


@cache
def _pv_kernel():
    return mx.fast.metal_kernel(
        name="spark_gqa16_gated_pv",
        input_names=["probs", "values", "gates"],
        output_names=["out"],
        header=WIDE_MMA32 + _GATE,
        source=_PV,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
    )


@mx.compile
def _probabilities(queries, keys, mask):
    scores = (queries * 0.0625) @ keys.swapaxes(-1, -2)
    if mask is not None:
        scores = mx.where(
            mask, scores, mx.array(mx.finfo(scores.dtype).min, scores.dtype)
        )
    return mx.softmax(scores, axis=-1, precise=True)


def gated_pv(queries, keys, values, gates, mask):
    rows, length = queries.shape[2], keys.shape[2]
    if isinstance(mask, str):
        mask = mx.arange(length - rows, length)[:, None] >= mx.arange(length)[None, :]
    probs = _probabilities(queries, keys, mask)
    splits = 4 if length <= 160 else 8 if length <= 1024 else 16
    return _pv_kernel()(
        inputs=[mx.contiguous(probs), mx.contiguous(values), mx.contiguous(gates)],
        template=[("M", rows), ("SPLITS", splits)],
        grid=(8 * splits * 32, rows, 1),
        threadgroup=(splits * 32, 1, 1),
        output_shapes=[(1, rows, 4096)],
        output_dtypes=[queries.dtype],
    )[0]


def project(attn, x, queries, state, weights):
    """Return a tuned projection or let the caller use its regular SDPA path."""
    rows = x.shape[1]
    if (
        queries.shape != (1, 16, rows, 256)
        or queries.dtype != mx.bfloat16
        or attn.scale != 0.0625
    ):
        return None
    prefill = rows in _out_mlp_prefill.ROWS
    if not prefill and rows not in (1, 4, 8):
        return None
    keys, values, mask = state.keys, state.values, state.mask
    if isinstance(keys, mx.array):
        if (
            not isinstance(values, mx.array)
            or keys.ndim != 4
            or keys.shape != values.shape
            or keys.shape[:2] != (1, 1)
            or keys.shape[-1] != 256
            or keys.dtype != values.dtype
            or keys.dtype != mx.bfloat16
        ):
            return None
        length = keys.shape[2]
        if prefill:
            if length < rows:
                return None
            window = isinstance(mask, mx.array)
            if window:
                if not (
                    attn._canonical_swa_mask(state)
                    and mask.shape == (rows, length)
                    and length - rows <= 511
                ):
                    return None
            elif not isinstance(mask, str) or mask != "causal":
                return None
            gated = _swa_prefill.gated_prefill(
                queries, keys, values, attn.g_proj(x), window=window
            )
        elif rows == 1:
            if attn.is_sliding or mask is not None or not 1 <= length <= 4097:
                return None
            decode = _swa_decode.gated_decode if length < 1024 else _gated_decode.decode
            gated = decode(queries, keys, values, attn.g_proj(x))
        else:
            # At long history the native value matmul wins for eight Full queries.
            if not rows <= length <= 4096 + rows:
                return None
            if not attn.is_sliding and rows == 8 and length > 520:
                return None
            if isinstance(mask, mx.array):
                if mask.dtype != mx.bool_:
                    return None
            elif mask is not None and mask != "causal":
                return None
            # At the rotating window boundary, the dual projection can read
            # the native head-major output directly and preserve its bits.
            if attn.is_sliding and rows == 8 and length >= 512:
                if len(weights) != 2:
                    return None
                output = attn._native_sdpa(queries, state)
                return _out_mlp.gated_project(output, x, attn.g_proj.weight, weights)
            gated = gated_pv(queries, keys, values, attn.g_proj(x), mask)
    else:
        config = attn.sdpa_config
        if (
            attn.is_sliding
            or not config.fused_quantized_sdpa
            or getattr(getattr(config, "_lithos_backend", None), "attention", False)
            or not _supports_int8_shape(
                queries, keys, values, cache=state.cache, mask=mask
            )
            or keys[0].shape[1] != 1
        ):
            return None
        length = keys[0].shape[2]
        rotated = isinstance(state.cache, HadamardQuantizedKVCache)
        if prefill:
            if not config.fused_quantized_sdpa_prefill or mask != "causal" or length < rows:
                return None
            gated = _wide_kv8_prefill.try_prefill(
                queries, keys, values, attn.scale, mask,
                hadamard=rotated, gate_logits=attn.g_proj(x),
            )
        elif rows == 1 and 1 <= length <= 2048:
            gated = _wide_kv8_short_decode.decode(
                queries,
                keys,
                values,
                attn.scale,
                hadamard=rotated,
                gate_logits=attn.g_proj(x),
            )
        elif (
            rows > 1
            and config.fused_quantized_sdpa_prefill
            and 1024 <= length <= 4096 + rows
            and not (length >= 4096 and rotated and rows == 4)
        ):
            gated = _wide_kv8_sdpa.multiquery_attention(
                queries,
                keys,
                values,
                attn.scale,
                causal=mask == "causal",
                hadamard=rotated,
                gate_logits=attn.g_proj(x),
            )
        else:
            return None
    return _out_mlp.project(gated, weights) if gated is not None else None
