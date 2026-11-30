"""Tiled full-attention prefill using a transient unpack of affine INT8 KV."""

import re
from functools import cache
from pathlib import Path

import mlx.core as mx

from ..kv_cache import rotate_hadamard
from . import _swa_prefill
from ._head_gate import _GATE
from ._wide_kv8_sdpa import available as _tensorops_available
from ._wide_kv8_short_decode import _HADAMARD

_MLX_ATTENTION = "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"
_SETUP = r"""
using AccumType = float;
using MaskType = bool;
constexpr int BD = 256, BQ = WM * 16, BK = 32, WN = 2;
const int QL = queries_shape[2], KL = keys_shape[2], H = queries_shape[1];
const int HK = keys_shape[1];
const bool align_Q = QL % BQ == 0, align_K = KL % BK == 0;
constexpr bool has_mask = false, do_causal = CAUSAL;
constexpr bool has_sinks = false, save_lse = false;
const AttnParams param_data{
    queries_shape[0], H, BD, QL, KL, H / HK, scale,
    (QL + BQ - 1) / BQ, (KL + BK - 1) / BK,
    QL / BQ, KL / BK, QL % BQ, KL % BK, KL - QL,
    {H * QL * BD, QL * BD, BD}, {HK * KL * BD, KL * BD, BD},
    {HK * KL * BD, KL * BD, BD}, {H * QL * BD, QL * BD, BD}
};
const thread AttnParams* params = &param_data;
const thread AttnMaskParams* mask_params = nullptr;
const device MaskType* mask = nullptr;
const device T* Q = queries;
const device T* K = keys;
const device T* V = values;
const device T* sinks = nullptr;
device float* LSE = nullptr;
device T* O = out;
const uint simd_lane_id = thread_index_in_simdgroup;
const uint simd_group_id = simdgroup_index_in_threadgroup;
const uint3 tid = threadgroup_position_in_grid;
const uint3 lid = thread_position_in_threadgroup;
"""


@cache
def _kernel():
    # Match the bundled MLX 0.32.4 headers. The kernel body keeps MLX's causal
    # offsets, tail loads and FP32 online softmax (Apple Inc., MIT).
    if mx.__version__ != "0.32.4" or not _tensorops_available():
        return None
    root = Path(mx.__file__).parent / "include"
    seen = set()

    def expand(name):
        if name in seen:
            return ""
        seen.add(name)
        source = (root / name).read_text().replace("#pragma once", "")
        return re.sub(
            r'^#include "(mlx/[^"]+)"',
            lambda match: expand(match[1]),
            source,
            flags=re.MULTILINE,
        )

    try:
        source = expand(_MLX_ATTENTION)
        declarations = source[:source.index("// clang-format off\ntemplate <")]
        definition = source.split("void attention_nax_dsplit(", 1)[1]
        body = definition.split("{ // clang-format on", 1)[1].strip()
    except (OSError, IndexError, ValueError):
        return None
    if not body.endswith("}"):
        return None
    header = re.sub(
        r"^constant bool \w+ \[\[function_constant\(\d+\)\]\];$",
        "",
        declarations,
        flags=re.MULTILINE,
    )
    return mx.fast.metal_kernel(
        name="spark_kv8_prefill_d256",
        input_names=["queries", "keys", "values", "scale"],
        output_names=["out"],
        header=header,
        source=_SETUP + body.removesuffix("}"),
        compile_options={"math_mode": "fast"},
    )


@cache
def _inverse_gate_kernel():
    return mx.fast.metal_kernel(
        name="spark3_prefill_inverse_hadamard_gate",
        input_names=["a", "gates"],
        output_names=["out"],
        header=_HADAMARD + _GATE,
        source="""
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.x;
        const uint token = row / 16, head = row % 16;
        auto src = reinterpret_cast<const device bfloat4*>(a + (head * M + token) * 256);
        auto dst = reinterpret_cast<device bfloat4*>(out + row * 256);
        float4 x = float4(src[lane]), y = float4(src[lane + 32]);
        hadamard256(x, y, lane);
        const float gate = float(head_gate(gates[row]));
        dst[lane] = bfloat4(float4(bfloat4(x)) * gate);
        dst[lane + 32] = bfloat4(float4(bfloat4(y)) * gate);
        """,
        compile_options={"math_mode": "safe"},
    )


def try_prefill(queries, keys, values, scale, mask, *, hadamard, gate_logits=None):
    """Run tiled prefill without materializing the full score matrix."""
    batch, heads, length, _ = queries.shape
    kv_heads, kv_length = keys[0].shape[1:3]
    if (
        not 128 <= length <= 4096
        or kv_length < length
        or heads // kv_heads not in (16, 32)
        or queries.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    if gate_logits is not None and (
        (batch, heads, kv_heads, queries.shape[-1]) != (1, 16, 1, 256)
        or queries.dtype != mx.bfloat16 or scale != 0.0625
        or gate_logits.shape != (1, length, heads) or gate_logits.dtype != queries.dtype
        or not isinstance(mask, str) or mask != "causal"
    ):
        return None
    kernel = _kernel()
    if kernel is None:
        return None

    keys, values = (
        mx.dequantize(*packed, group_size=32, bits=8)
        for packed in (keys, values)
    )
    short_prefix = length > 1024 and kv_length <= 8192
    query_warps = 2 if short_prefix or length < 511 or length > 2048 else 4
    query_tile = query_warps * 16
    threads = query_warps * 64
    # Short prefixes have fewer KV rows than grouped query rows. Invert the
    # rotation on the unpacked K/V so Q and the output stay in their basis.
    if hadamard and short_prefix:
        keys, values = rotate_hadamard(keys), rotate_hadamard(values)
    elif hadamard:
        queries = rotate_hadamard(queries)
    if gate_logits is not None and (not hadamard or short_prefix):
        return _swa_prefill.gated_prefill(queries, keys, values, gate_logits, warps=query_warps)
    output = kernel(
        inputs=[queries, keys, values, mx.array(scale, dtype=mx.float32)],
        template=[("T", queries.dtype), ("WM", query_warps), ("CAUSAL", mask == "causal")],
        grid=(((length + query_tile - 1) // query_tile) * threads, heads, batch),
        threadgroup=(threads, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]
    if gate_logits is not None:
        return _inverse_gate_kernel()(
            inputs=[output, gate_logits],
            template=[("M", length)],
            grid=(length * 16 * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, length, 4096)],
            output_dtypes=[queries.dtype],
        )[0]
    return rotate_hadamard(output) if hadamard and not short_prefix else output
