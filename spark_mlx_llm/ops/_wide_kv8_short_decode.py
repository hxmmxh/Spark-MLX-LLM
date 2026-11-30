"""Single-dispatch G32 KV8 decode around a 1K context."""

from functools import cache

import mlx.core as mx

from ._head_gate import kv_store_header

_HADAMARD = r"""
inline float4 butterflies4(float4 x) {
    const float a = x[0] + x[1], b = x[0] - x[1];
    const float c = x[2] + x[3], d = x[2] - x[3];
    return float4(a + c, b + d, a - c, b - d);
}

inline void hadamard256(thread float4& a, thread float4& b, uint lane) {
    a = butterflies4(a);
    b = butterflies4(b);
    #pragma unroll
    for (uint bit = 1; bit < 32; bit *= 2) {
        const float4 av = simd_shuffle_xor(a, bit), bv = simd_shuffle_xor(b, bit);
        if (lane & bit) {
            a = av - a;
            b = bv - b;
        } else {
            a += av;
            b += bv;
        }
    }
    const float4 upper = (a - b) * 0.0625f;
    a = (a + b) * 0.0625f;
    b = upper;
}
"""

_SOURCE = r"""
const uint head = threadgroup_position_in_grid.x;
#ifdef SPARK_HEAD_GATE
const float gate = float(head_gate(gates[head]));
#endif
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint N = keys_shape[2];
const ulong offset = ulong(head / G) * N;
const device uint* K = keys + offset * 64;
const device uint* V = values + offset * 64;
const device T* ks = key_scales + offset * 8;
const device T* kb = key_biases + offset * 8;
const device T* vs = value_scales + offset * 8;
const device T* vb = value_biases + offset * 8;

constexpr uint ITEMS = 8;
const uint col = lane * 2, meta = lane / 4;
const device auto* q = reinterpret_cast<const device metal::vec<T, 4>*>(
    queries + ulong(head) * 256);
threadgroup metal::vec<T, 4> query_shared[HADAMARD ? 64 : 1];
threadgroup T output_shared[HADAMARD ? 256 : 1];
threadgroup float partials[W * 256], maxs[W], sums[W];

float4 q0, q1;
if constexpr (HADAMARD) {
    // Only one SIMD group rotates Q. All groups consume it while scanning K/V.
    if (sg == 0) {
        float4 a = float4(q[lane]), b = float4(q[lane + 32]);
        hadamard256(a, b, lane);
        query_shared[lane] = metal::vec<T, 4>(a);
        query_shared[lane + 32] = metal::vec<T, 4>(b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q0 = float4(query_shared[col]);
    q1 = float4(query_shared[col + 1]);
} else {
    q0 = float4(q[col]);
    q1 = float4(q[col + 1]);
}
const float scale2 = scale * 1.4426950408889634f;
q0 *= scale2;
q1 *= scale2;
const float qsum = dot(q0 + q1, float4(1.f));

float high = -MAXFLOAT, den = 0.f, acc_bias = 0.f;
float4 acc0(0.f), acc1(0.f);
auto accumulate_block = [&](uint block, auto full_block) {
    constexpr bool FULL_BLOCK = decltype(full_block)::value;
    float scores[ITEMS];
    #pragma unroll
    for (uint i = 0; i < ITEMS; ++i) {
        const uint token = block * ITEMS + i;
        float dotp = 0.f;
        if (FULL_BLOCK || token < N) {
            const uint packed = token * 64 + col, sm = token * 8 + meta;
            const float4 k0 = float4(as_type<uchar4>(K[packed]));
            const float4 k1 = float4(as_type<uchar4>(K[packed + 1]));
            dotp = fma(dot(q0, k0) + dot(q1, k1), float(ks[sm]), qsum * float(kb[sm]));
        }
        const float total = simd_sum(dotp);
        scores[i] = FULL_BLOCK || token < N ? total : -MAXFLOAT;
    }
    float next = high;
    #pragma unroll
    for (uint i = 0; i < ITEMS; ++i) next = max(next, scores[i]);
    const float alpha = fast::exp2(high - next);
    high = next;
    den *= alpha;
    acc0 *= alpha;
    acc1 *= alpha;
    acc_bias *= alpha;
    // A lane owns eight columns from a single affine group, so the weighted
    // value bias can be accumulated once for all eight output columns.
    #pragma unroll
    for (uint i = 0; i < ITEMS; ++i) {
        const uint token = block * ITEMS + i;
        if (FULL_BLOCK || token < N) {
            const float probability = fast::exp2(scores[i] - high);
            const uint packed = token * 64 + col, sm = token * 8 + meta;
            const float4 v0 = float4(as_type<uchar4>(V[packed]));
            const float4 v1 = float4(as_type<uchar4>(V[packed + 1]));
            const float weight = probability * float(vs[sm]);
            acc0 = fma(float4(weight), v0, acc0);
            acc1 = fma(float4(weight), v1, acc1);
            acc_bias = fma(probability, float(vb[sm]), acc_bias);
            den += probability;
        }
    }
};
const uint full_blocks = N / ITEMS;
for (uint block = sg; block < full_blocks; block += W) {
    accumulate_block(block, metal::true_type{});
}
if constexpr (!ALIGNED) {
    // The final block belongs to the same SIMD group as in the full-block loop.
    if (sg == full_blocks % W) {
        accumulate_block(full_blocks, metal::false_type{});
    }
}
if (lane == 0) {
    maxs[sg] = high;
    sums[sg] = den;
}
threadgroup auto* partial = reinterpret_cast<threadgroup float4*>(partials + sg * 256);
partial[col] = acc0 + acc_bias;
partial[col + 1] = acc1 + acc_bias;
threadgroup_barrier(mem_flags::mem_threadgroup);

const float peak = simd_max(lane < W ? maxs[lane] : -MAXFLOAT);
const float weight = lane < W ? fast::exp2(maxs[lane] - peak) : 0.f;
const float total = simd_sum(lane < W ? weight * sums[lane] : 0.f);
const uint dim = sg * 32 + lane;
if (dim < 256) {
    float result = 0.f;
    #pragma unroll
    for (uint w = 0; w < W; ++w)
        result = fma(simd_shuffle(weight, w), partials[w * 256 + dim], result);
    if constexpr (HADAMARD) output_shared[dim] = T(result / total);
    else out[ulong(head) * 256 + dim] = STORE_ONE(result / total);
}
if constexpr (HADAMARD) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const auto* s = reinterpret_cast<const threadgroup metal::vec<T, 4>*>(output_shared);
        float4 a = float4(s[lane]), b = float4(s[lane + 32]);
        hadamard256(a, b, lane);
        auto* o = reinterpret_cast<device metal::vec<T, 4>*>(out + ulong(head) * 256);
        o[lane] = STORE_FOUR(a);
        o[lane + 32] = STORE_FOUR(b);
    }
}
"""


@cache
def _kernel(gated=False):
    return mx.fast.metal_kernel(
        name="spark_kv8_short_gated" if gated else "spark_kv8_short_decode",
        input_names=["queries", "keys", "key_scales", "key_biases",
                     "values", "value_scales", "value_biases", "scale"] + (["gates"] if gated else []),
        output_names=["out"],
        header=_HADAMARD + kv_store_header(gated),
        source=_SOURCE,
        compile_options={"math_mode": "fast"},
    )


def decode(queries, keys, values, scale, *, hadamard, gate_logits=None):
    heads = queries.shape[1]
    warps = 8 if heads == 32 and hadamard else 16
    threads = 32 * warps
    gated = gate_logits is not None
    return _kernel(gated)(
        inputs=[queries, *keys, *values, scale] + ([gate_logits] if gated else []),
        template=[
            ("T", queries.dtype),
            ("W", warps),
            ("G", heads),
            ("ALIGNED", keys[0].shape[2] % 8 == 0),
            ("HADAMARD", hadamard),
        ],
        grid=(threads * heads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(1, 1, heads * 256) if gated else queries.shape],
        output_dtypes=[queries.dtype],
    )[0]
