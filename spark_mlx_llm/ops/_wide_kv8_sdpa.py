"""Metal TensorOps split-KV attention over affine INT8/G32 for GQA 16 and 32."""

from functools import cache

import mlx.core as mx

from ..kv_cache import rotate_hadamard
from ._head_gate import kv_store_header
from ._metal_mma import WIDE_MMA32, supports_m5_tensor_ops as available
from ._wide_kv8_short_decode import _HADAMARD

_HEADER = WIDE_MMA32 + r"""
// Each affine group supplies two 16-wide fragments with the same metadata.
template <typename T>
inline void load_kv_pair(
    const device uint* data, const device T* scales, const device T* biases,
    uint token, uint group, uint column, uint length, bool aligned,
    thread Frag<T>& first, thread Frag<T>& second
) {
    #pragma unroll
    for (uint row = 0; row < 2; ++row) {
        const uint t = token + row * 8;
        float4 low(0.0f), high(0.0f);
        if (aligned || t < length) {
            const uint index = t * 64 + group * 8 + column / 4;
            const uint metadata = t * 8 + group;
            const float scale = float(scales[metadata]), bias = float(biases[metadata]);
            low = fma(float4(as_type<uchar4>(data[index])), float4(scale), float4(bias));
            high = fma(float4(as_type<uchar4>(data[index + 4])), float4(scale), float4(bias));
        }
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            first[row * 4 + j] = T(low[j]);
            second[row * 4 + j] = T(high[j]);
        }
    }
}
"""

_DECODE_SETUP = r"""
constexpr uint TILE = 32;
const uint lane = thread_index_in_simdgroup;
const uint head_tile = threadgroup_position_in_grid.y;
const uint split = threadgroup_position_in_grid.x;
const uint kh = head_tile / (G / 16);
const uint head0 = head_tile * 16;
const uint kv_length = keys_shape[2];
#ifdef SPARK_KV8_MULTIQUERY
const uint query = threadgroup_position_in_grid.z;
const uint query_length = queries_shape[2];
// Queries correspond to the last query_length positions in the effective cache.
const uint N = CAUSAL ? kv_length - query_length + query + 1 : kv_length;
#else
constexpr uint query = 0, query_length = 1;
const uint N = kv_length;
#endif
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;

const ulong kv_offset = ulong(kh) * kv_length;
const device T* Q = queries + (ulong(head0) * query_length + query) * 256;
const device uint* K = keys + kv_offset * 64;
const device uint* V = values + kv_offset * 64;
const device T* ks = key_scales + kv_offset * 8;
const device T* kb = key_biases + kv_offset * 8;
const device T* vs = value_scales + kv_offset * 8;
const device T* vb = value_biases + kv_offset * 8;

auto q_frag = [&](uint d) {
    Frag<T> q;
    #pragma unroll
    for (uint r = 0; r < 2; ++r)
        #pragma unroll
        for (uint c = 0; c < 4; ++c)
            q[r * 4 + c] = Q[(fm + 8 * r) * query_length * 256 + d * 16 + fn + c];
    return q;
};
Frag<float> acc[16];
#pragma unroll
for (uint d = 0; d < 16; ++d) {
    acc[d] = Frag<float>(0.0f);
}
float2 maxs_local(-MAXFLOAT), sums_local(0.0f);
const uint tiles = (N + TILE - 1) / TILE;
constexpr uint partitions = SPLITS;
const uint common = tiles / partitions, remainder = tiles % partitions;
const uint begin = split * common + min(split, remainder);
const uint count = common + uint(split < remainder);
constexpr uint KFRAGS = TILE / 16;
const float q_scale = scale * 1.4426950408889634f;
"""

_DECODE_TILE = r"""
    Frag<float> scores[KFRAGS];
    #pragma unroll
    for (uint t = 0; t < KFRAGS; ++t)
        scores[t] = Frag<float>(0.0f);
    #pragma clang loop unroll_count(2)
    for (uint d = 0; d < 16; d += 2) {
        Frag<T> q0 = q_frag(d), q1 = q_frag(d + 1);
        const uint group = d / 2;
        Frag<T> k00, k01, k10, k11;
        const uint token = first + fm;
        load_kv_pair(K, ks, kb, token, group, fn, N, FULL_TILE, k00, k10);
        load_kv_pair(K, ks, kb, token + 16, group, fn, N, FULL_TILE, k01, k11);
        wide_mma32<T, true>(scores[0], scores[1], q0, q1, k00, k01, k10, k11);
    }

    // Online softmax stays in FP32. Normalize across splits in the merge.
    float2 new_max = maxs_local;
    #pragma unroll
    for (uint t = 0; t < KFRAGS; ++t) {
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            scores[t][e] = (FULL_TILE || first + t * 16 + fn + e % 4 < N) ?
                scores[t][e] * q_scale : -MAXFLOAT;
            new_max[e / 4] = max(new_max[e / 4], scores[t][e]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        new_max[r] = max(new_max[r], simd_shuffle_xor(new_max[r], 1));
        new_max[r] = max(new_max[r], simd_shuffle_xor(new_max[r], 8));
    }
    const float2 factor = fast::exp2(maxs_local - new_max);
    maxs_local = new_max;
    float2 tile_sum(0.0f);
    Frag<T> probability[KFRAGS];
    #pragma unroll
    for (uint t = 0; t < KFRAGS; ++t) {
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            float p = fast::exp2(scores[t][e] - new_max[e / 4]);
            tile_sum[e / 4] += p;
            probability[t][e] = T(p);
        }
    }
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        tile_sum[r] += simd_shuffle_xor(tile_sum[r], 1);
        tile_sum[r] += simd_shuffle_xor(tile_sum[r], 8);
    }
    sums_local = fma(sums_local, factor, tile_sum);

    #pragma unroll
    for (uint d = 0; d < 16; d += 2) {
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            acc[d][e] *= factor[e / 4];
            acc[d + 1][e] *= factor[e / 4];
        }
        const uint group = d / 2;
        Frag<T> v00, v01, v10, v11;
        const uint token = first + fm;
        load_kv_pair(V, vs, vb, token, group, fn, N, FULL_TILE, v00, v01);
        load_kv_pair(V, vs, vb, token + 16, group, fn, N, FULL_TILE, v10, v11);
        wide_mma32<T, false>(acc[d], acc[d + 1], probability[0], probability[1],
                            v00, v01, v10, v11);
    }
"""

_DECODE_STORE = r"""
#pragma unroll
for (uint r = 0; r < 2; ++r) {
    const uint head = head0 + fm + 8 * r;
    const ulong out_row = (ulong(head) * query_length + query) * partitions + split;
    if (fn == 0) {
        sums[out_row] = sums_local[r];
        maxs[out_row] = maxs_local[r];
    }
    #pragma unroll
    for (uint d = 0; d < 16; ++d)
        #pragma unroll
        for (uint c = 0; c < 4; ++c)
            partials[out_row * 256 + d * 16 + fn + c] = acc[d][r * 4 + c];
}
"""

_DECODE = (
    _DECODE_SETUP
    + r"""
// All 16 query heads in this tile share the same decoded K and V fragments.
for (uint off = 0; off < count; ++off) {
    const uint first = (begin + off) * TILE;
"""
    + _DECODE_TILE.replace("FULL_TILE", "ALIGNED")
    + "}\n"
    + _DECODE_STORE
)

_DECODE_TAIL = (
    _DECODE_SETUP
    + r"""
auto accumulate_tile = [&](uint first, auto full_tile) {
    constexpr bool FULL_TILE = decltype(full_tile)::value;
"""
    + _DECODE_TILE
    + r"""
};
const uint full_tiles = N / TILE;
const uint end = begin + count;
for (uint tile = begin; tile < min(end, full_tiles); ++tile) {
    accumulate_tile(tile * TILE, metal::true_type{});
}
// A causal query can have fewer visible tiles than the launch has partitions.
if (end > begin && end > full_tiles) {
    accumulate_tile(full_tiles * TILE, metal::false_type{});
}
"""
    + _DECODE_STORE
)

_MERGE = r"""
const uint dim = thread_position_in_threadgroup.x;
const uint query_row = threadgroup_position_in_grid.y;
#ifdef SPARK_HEAD_GATE
const uint out_row = (query_row % M) * 16 + query_row / M;
const float gate = float(head_gate(gates[out_row]));
#else
const uint out_row = query_row;
#endif
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr uint split_count = SPLITS;
const ulong row = ulong(query_row) * split_count;
threadgroup float warp_max[8], warp_sum[8], weights[SPLITS];
threadgroup T unpacked[INVERSE ? 256 : 1];
const float m = dim < split_count ? maxs[row + dim] : -MAXFLOAT;
const float group_max = simd_max(m);
if (lane == 0) warp_max[sg] = group_max;
threadgroup_barrier(mem_flags::mem_threadgroup);

const float global_max = simd_max(lane < 8 ? warp_max[lane] : -MAXFLOAT);
// Compute one weight per split for the current query row.
float weighted_sum = 0.0f;
if (dim < split_count) {
    const float w = fast::exp2(m - global_max);
    weights[dim] = w;
    weighted_sum = w * sums[row + dim];
}
const float group_sum = simd_sum(weighted_sum);
if (lane == 0) warp_sum[sg] = group_sum;
threadgroup_barrier(mem_flags::mem_threadgroup);

const float denominator = simd_sum(lane < 8 ? warp_sum[lane] : 0.0f);
const device float* src = partials + row * 256 + dim;
float acc = 0.0f;
#pragma clang loop unroll_count(4)
for (uint s = 0; s < split_count; ++s) acc = fma(weights[s], src[s * 256], acc);
if constexpr (INVERSE) {
    unpacked[dim] = T(acc / denominator);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const auto* src = reinterpret_cast<const threadgroup metal::vec<T, 4>*>(unpacked);
        float4 a = float4(src[lane]), b = float4(src[lane + 32]);
        hadamard256(a, b, lane);
        auto* dst = reinterpret_cast<device metal::vec<T, 4>*>(out + out_row * 256);
        dst[lane] = STORE_FOUR(a);
        dst[lane + 32] = STORE_FOUR(b);
    }
} else {
    out[out_row * 256 + dim] = STORE_ONE(acc / denominator);
}
"""


@cache
def _kernels(multiquery=False, gated=False):
    decode_name = "spark_kv8_wide_gqa_multiquery" if multiquery else "spark_kv8_wide_gqa_decode"
    header = _HEADER + ("\n#define SPARK_KV8_MULTIQUERY\n" if multiquery else "")
    decode = mx.fast.metal_kernel(
        name=decode_name,
        input_names=[
            "queries",
            "keys",
            "key_scales",
            "key_biases",
            "values",
            "value_scales",
            "value_biases",
            "scale",
        ],
        output_names=["partials", "sums", "maxs"],
        header=header,
        source=_DECODE_TAIL if multiquery else _DECODE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "fast"},
    )
    merge = mx.fast.metal_kernel(
        name="spark_kv8_wide_gqa_merge" + ("_gated" if gated else ""),
        input_names=["partials", "sums", "maxs"] + (["gates"] if gated else []),
        output_names=["out"],
        source=_MERGE,
        header=_HADAMARD + kv_store_header(gated),
        compile_options={"math_mode": "fast"},
    )
    return decode, merge


def _decode_attention(
    queries, keys, values, scale, splits, *, inverse=False, causal=False, gate_logits=None,
):
    batch, heads, query_length, dim = queries.shape
    kv_heads, length = keys[0].shape[1:3]
    rows = batch * heads * query_length
    multiquery = query_length > 1
    gated = gate_logits is not None
    decode, merge = _kernels(multiquery, gated)
    decode_template = [
        ("T", queries.dtype),
        ("G", heads // kv_heads),
        ("SPLITS", splits),
        ("ALIGNED", length % 32 == 0),
    ]
    if multiquery:
        decode_template.append(("CAUSAL", causal))
    partials = decode(
        inputs=[queries, *keys, *values, scale],
        template=decode_template,
        grid=(splits * 32, batch * heads // 16, query_length),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (rows, splits, dim),
            (rows, splits),
            (rows, splits),
        ],
        output_dtypes=[mx.float32] * 3,
    )
    merge_template = [("T", queries.dtype), ("SPLITS", splits), ("INVERSE", inverse)]
    return merge(
        inputs=[*partials, gate_logits] if gated else partials,
        template=merge_template + ([("M", query_length)] if gated else []),
        grid=(dim, rows, 1),
        threadgroup=(dim, 1, 1),
        output_shapes=[(batch, query_length, heads * dim) if gated else queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def decode(queries, keys, values, scale):
    kv_heads, length = keys[0].shape[1:3]
    gqa = queries.shape[1] // kv_heads
    # Limit partitions to the number of 32-token tiles. Different head counts
    # have different partial-output costs on M5.
    splits = min((length + 31) // 32, 192 if gqa == 16 else 160)
    return _decode_attention(queries, keys, values, scale, splits)


def multiquery_attention(queries, keys, values, scale, *, causal, hadamard=False, gate_logits=None):
    """Split the visible KV history of each position and group of 16 query heads."""
    batch, heads, query_length, _ = queries.shape
    kv_heads, length = keys[0].shape[1:3]
    tiles = (length + 31) // 32
    query_groups = batch * (heads // 16) * query_length
    split_target = max(1, 256 // query_groups)
    if (
        batch == kv_heads == 1 and heads == 16
        and queries.dtype == mx.bfloat16 and length >= 4096
    ):
        # The fixed threadgroup budget leaves long splits for short-M GQA16.
        # These counts balance the scan length against the FP32 merge workspace.
        if query_length == 2:
            if length >= 8192:
                split_target = 160
            elif length <= 4608:
                split_target = 80
        elif 3 <= query_length <= 4:
            split_target = 80
        elif 5 <= query_length <= 8 and length >= 12288:
            split_target = 64 if query_length == 5 else 80
    splits = min(tiles, split_target)
    if hadamard:
        queries = rotate_hadamard(queries)
    return _decode_attention(
        queries, keys, values, scale, splits, inverse=hadamard,
        causal=causal, gate_logits=gate_logits,
    )
