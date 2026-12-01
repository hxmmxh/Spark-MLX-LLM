"""Split-KV sparse attention over the QSA block list, without packed K/V."""

from functools import cache

import mlx.core as mx

from ._metal_mma import WIDE_MMA32, supports_m5_tensor_ops

_PARTIAL = r"""
const uint part = thread_position_in_grid.x / 32, head0 = thread_position_in_grid.y * 16;
const uint row = thread_position_in_grid.z, lane = thread_index_in_simdgroup;
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const uint heads = q_shape[1], k = ids_shape[2];
#ifdef QSA_CACHE_SUFFIX
const uint last = keys_shape[2] - q_shape[2] + row;
#else
const uint last = positions[row * positions_strides[0]];
#endif
const uint complete = (last + 1) / RATIO;
const uint slots = k * RATIO + RATIO - 1, parts = (slots + TILE - 1) / TILE;
auto token_at = [&](uint slot) -> int {
    if (slot < k * RATIO) {
        uint block = ids[row * ids_strides[1] + (slot / RATIO) * ids_strides[2]];
#ifdef QSA_CACHE_SUFFIX
        // Every selected block is complete and visible to this query.
        return int(block * RATIO + slot % RATIO);
#else
        return block < complete ? int(block * RATIO + slot % RATIO) : -1;
#endif
    }
    uint token = complete * RATIO + slot - k * RATIO;
    return slot < slots && token <= last ? int(token) : -1;
};
// Each lane owns 4 contiguous head dimensions for two heads or tokens.
auto load_frag = [&](auto src, long a, long b, bool2 valid, long stride, uint d) {
    Frag<T> frag;
    if (stride == 1) {
        using Packed = metal::packed_vec<T, 4>;
        const uint col = d * 16 + fn;
        metal::vec<T, 4> lo(0), hi(0);
        if (valid.x)
            lo = metal::vec<T, 4>(*reinterpret_cast<const device Packed *>(src + a + col));
        if (valid.y)
            hi = metal::vec<T, 4>(*reinterpret_cast<const device Packed *>(src + b + col));
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
            frag[c] = lo[c];
            frag[4 + c] = hi[c];
        }
    } else {
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
            long col = (d * 16 + fn + c) * stride;
            frag[c] = valid.x ? src[a + col] : T(0);
            frag[4 + c] = valid.y ? src[b + col] : T(0);
        }
    }
    return frag;
};
const long qa = (head0 + fm) * q_strides[1] + row * q_strides[2];
// The 8-head variant duplicates its Q rows inside the 16-row MMA fragment.
const long qb = HALF_HEADS ? qa : qa + 8 * q_strides[1];
constexpr uint pairs = TILE / 32;
// Compute QK for 16 query heads sharing the same selected tokens.
Frag<float> scores[pairs * 2];
float2 high(-MAXFLOAT), den(0.f);
#pragma clang loop unroll(disable)
for (uint t = 0; t < pairs; ++t) {
    const uint first = part * TILE + t * 32;
    int4 ix(token_at(first + fm), token_at(first + fm + 8), token_at(first + fm + 16),
            token_at(first + fm + 24));
    long4 base = long4(ix) * keys_strides[2];
    Frag<float> s0(0.f), s1(0.f);
#pragma clang loop unroll_count(2)
    for (uint d = 0; d < 16; d += 2) {
        auto q0 = load_frag(q, qa, qb, bool2(true), q_strides[3], d);
        auto q1 = load_frag(q, qa, qb, bool2(true), q_strides[3], d + 1);
        auto k00 = load_frag(keys, base.x, base.y, ix.xy >= 0, keys_strides[3], d);
        auto k01 = load_frag(keys, base.z, base.w, ix.zw >= 0, keys_strides[3], d);
        auto k10 = load_frag(keys, base.x, base.y, ix.xy >= 0, keys_strides[3], d + 1);
        auto k11 = load_frag(keys, base.z, base.w, ix.zw >= 0, keys_strides[3], d + 1);
        wide_mma32<T, true>(s0, s1, q0, q1, k00, k01, k10, k11);
    }
#pragma unroll
    for (uint e = 0; e < 8; ++e) {
        uint col = first + fn + e % 4;
        float a = token_at(col) >= 0 ? s0[e] * float(scale) : -MAXFLOAT;
        float b = token_at(col + 16) >= 0 ? s1[e] * float(scale) : -MAXFLOAT;
        scores[t * 2][e] = a;
        scores[t * 2 + 1][e] = b;
        high[e / 4] = max(high[e / 4], max(a, b));
    }
}
#pragma unroll
for (uint r = 0; r < 2; ++r) {
    high[r] = max(high[r], simd_shuffle_xor(high[r], 1));
    high[r] = max(high[r], simd_shuffle_xor(high[r], 8));
}
// PV uses BF16 matrix operands with FP32 accumulation. Keep the exact
// FP32 softmax denominator for the final cross-partition normalization.
Frag<float> acc[16];
#pragma unroll
for (uint d = 0; d < 16; ++d)
    acc[d] = Frag<float>(0.f);
#pragma clang loop unroll(disable)
for (uint t = 0; t < pairs; ++t) {
    const uint first = part * TILE + t * 32;
    int4 ix(token_at(first + fm), token_at(first + fm + 8), token_at(first + fm + 16),
            token_at(first + fm + 24));
    long4 base = long4(ix) * values_strides[2];
    Frag<T> p0, p1;
#pragma unroll
    for (uint e = 0; e < 8; ++e) {
        float x = scores[t * 2][e], y = scores[t * 2 + 1][e];
        float a = x == -MAXFLOAT ? 0.f : fast::exp(x - high[e / 4]);
        float b = y == -MAXFLOAT ? 0.f : fast::exp(y - high[e / 4]);
        p0[e] = T(a);
        p1[e] = T(b);
        den[e / 4] += a + b;
    }
#pragma clang loop unroll_count(2)
    for (uint d = 0; d < 16; d += 2) {
        auto v00 = load_frag(values, base.x, base.y, ix.xy >= 0, values_strides[3], d);
        auto v01 = load_frag(values, base.x, base.y, ix.xy >= 0, values_strides[3], d + 1);
        auto v10 = load_frag(values, base.z, base.w, ix.zw >= 0, values_strides[3], d);
        auto v11 = load_frag(values, base.z, base.w, ix.zw >= 0, values_strides[3], d + 1);
        wide_mma32<T, false>(acc[d], acc[d + 1], p0, p1, v00, v01, v10, v11);
    }
}
#pragma unroll
for (uint r = 0; r < (HALF_HEADS ? 1 : 2); ++r) {
    const size_t record = (size_t(row) * heads + head0 + fm + 8 * r) * parts + part;
    den[r] += simd_shuffle_xor(den[r], 1);
    den[r] += simd_shuffle_xor(den[r], 8);
    if (fn == 0) {
        stats[2 * record] = high[r];
        stats[2 * record + 1] = den[r];
    }
#pragma unroll
    for (uint d = 0; d < 16; ++d)
#pragma unroll
        for (uint c = 0; c < 4; ++c)
            partial[record * 256 + d * 16 + fn + c] = acc[d][r * 4 + c];
}
"""

_MERGE = r"""
const uint head = threadgroup_position_in_grid.y, row = threadgroup_position_in_grid.z;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint parts = partial_shape[2], heads = partial_shape[1];
const size_t base = (size_t(row) * heads + head) * parts;
threadgroup float factors[MAX_PARTS];
if (simdgroup_index_in_threadgroup == 0) {
    float high = -MAXFLOAT;
    for (uint i = lane; i < parts; i += 32)
        high = max(high, stats[(base + i) * 2]);
    high = simd_max(high);
    float sum = 0.f;
    for (uint i = lane; i < parts; i += 32) {
        float a = fast::exp(stats[(base + i) * 2] - high);
        factors[i] = a;
        sum += a * stats[(base + i) * 2 + 1];
    }
    sum = simd_sum(sum);
    for (uint i = lane; i < parts; i += 32)
        factors[i] /= sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.f;
for (uint i = 0; i < parts; ++i)
    total = fma(partial[(base + i) * 256 + tid], factors[i], total);
T result = T(total);
#ifdef QSA_OUTPUT_GATE
// Match MLX Sigmoid's FP32 expression before rounding the gate to BF16.
float gate_logit = float(gates[head]);
float y = 1.f / (1.f + metal::precise::exp(metal::abs(gate_logit)));
T gate = T(gate_logit < 0.f ? y : 1.f - y);
result = T(float(result) * float(gate));
#endif
out[(size_t(head) * partial_shape[0] + row) * 256 + tid] = result;
"""


@cache
def _partial(cache_suffix=False):
    return mx.fast.metal_kernel(
        name="spark_qsa_decode_attention" if cache_suffix else "spark_qsa_block_attention",
        input_names=["q", "keys", "values", "ids", *([] if cache_suffix else ["positions"]), "scale"],
        output_names=["partial", "stats"],
        header=WIDE_MMA32,
        ensure_row_contiguous=False,
        source=("#define QSA_CACHE_SUFFIX\n" if cache_suffix else "") + _PARTIAL,
    )


@cache
def _merge(gated=False):
    return mx.fast.metal_kernel(
        name="spark_qsa_merge_gated_attention" if gated else "spark_qsa_merge_attention",
        input_names=["partial", "stats", "gates"] if gated else ["partial", "stats"],
        output_names=["out"],
        source=("#define QSA_OUTPUT_GATE\n" if gated else "") + _MERGE,
    )


def supports(q, keys, values, ratio, budget):
    return (
        q.shape[0] == 1
        and (
            q.shape[1] in (16, 32)
            or (q.shape[1] == 8 and (1 <= q.shape[2] <= 8 or q.shape[2] >= 256))
        )
        and q.shape[3] == 256
        and keys.shape == values.shape == (1, 1, keys.shape[2], 256)
        and q.dtype == keys.dtype == values.dtype == mx.bfloat16
        and ratio == 4
        and budget == 512
        and mx.default_device() == mx.gpu
        and supports_m5_tensor_ops()
    )


def block_attention(q, keys, values, ids, positions, ratio, scale, *, tile=None, gates=None):
    """positions=None denotes a cache suffix with valid causal block IDs in every row."""
    _, heads, rows, dim = q.shape
    if ids.shape[-1] == 0:
        # Before the first complete block, block zero is masked by complete=0.
        # Give Metal a nonempty input buffer; only the causal tail contributes.
        ids = mx.zeros((1, rows, 1), dtype=mx.uint32)
    if tile is None:
        # Longer caches spread each row's sparse reads over more threadgroups.
        if keys.shape[2] >= 98_304 and heads == 32 and rows >= 12:
            # Larger query batches supply parallelism across rows; longer KV tiles
            # then cut down the number of FP32 partials written for the merge.
            tile = 256
        elif keys.shape[2] >= 65536:
            tile = 64 if rows >= 8 else 32
        else:
            tile = 64 if rows == 1 else 128
    parts = (ids.shape[-1] * ratio + ratio - 1 + tile - 1) // tile
    cache_suffix = positions is None
    partial, stats = _partial(cache_suffix)(
        inputs=[q, keys, values, ids, *([] if cache_suffix else [positions]), scale],
        template=[("T", q.dtype), ("RATIO", ratio), ("TILE", tile), ("HALF_HEADS", heads == 8)],
        grid=(parts * 32, (heads + 15) // 16, rows),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, heads, parts, dim), (rows, heads, parts, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _merge(gates is not None)(
        inputs=[partial, stats, gates] if gates is not None else [partial, stats],
        template=[("T", q.dtype), ("MAX_PARTS", 1 << (parts - 1).bit_length())],
        grid=(dim, heads, rows),
        threadgroup=(dim, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
