"""Single-token BF16 sliding-window attention with gated writeback.

The online softmax and SIMD reduction follow MLX's sdpa_vector.h
(Copyright Apple Inc., MIT).
"""

from functools import cache

import mlx.core as mx

_SOURCE = r"""
constexpr uint head_width = 256;
constexpr uint groups = 32;
constexpr uint aggregate = 4;
constexpr uint components = head_width / 32;
const uint head = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const uint count = keys_shape[2];
float q[components];
float accum[components] = {};
threadgroup float maxima[32];
threadgroup float sums[32];
threadgroup float partial[aggregate * 32 * groups];

#pragma clang loop unroll(full)
for (uint i = 0; i < components; ++i) {
    q[i] = 0.0625f * float(queries[head * head_width + lane * components + i]);
}
float max_score = -FLT_MAX;
float sum_score = 0;
for (uint t = sg; t < count; t += groups) {
    const device bfloat16_t* k = keys + t * head_width + lane * components;
    const device bfloat16_t* v = values + t * head_width + lane * components;
    float score = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < components; ++i) score += q[i] * float(k[i]);
    score = simd_sum(score);
    const float next_max = max(max_score, score);
    const float factor = fast::exp(max_score - next_max);
    const float p = fast::exp(score - next_max);
    max_score = next_max;
    sum_score = sum_score * factor + p;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < components; ++i) accum[i] = accum[i] * factor + p * float(v[i]);
}
if (lane == 0) {
    maxima[sg] = max_score;
    sums[sg] = sum_score;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float factor = fast::exp(maxima[lane] - simd_max(maxima[lane]));
const float denominator = simd_sum(sums[lane] * factor);

const float logit = float(gates[head]);
const float exp_negative_abs = precise::exp(-abs(logit));
const float numerator = logit >= 0 ? 1.0f : exp_negative_abs;
const float gate = float(bfloat16_t(numerator / (1.0f + exp_negative_abs)));
for (uint base = 0; base < components; base += aggregate) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < aggregate; ++i) {
        partial[i * 32 * groups + lane * groups + sg] = accum[base + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint col = sg;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < aggregate; ++i) {
            const float local = partial[i * 32 * groups + col * groups + lane];
            const float value = simd_sum(local * factor);
            if (lane == 0) {
                const bfloat16_t rounded = bfloat16_t(denominator == 0 ? value : value / denominator);
                out[head * head_width + col * components + base + i] =
                    bfloat16_t(float(rounded) * gate);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


def supports(queries, keys, values):
    return (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and queries.shape == (1, 16, 1, 256)
        and queries.dtype == mx.bfloat16
        and isinstance(keys, mx.array)
        and isinstance(values, mx.array)
        and keys.ndim == 4
        and keys.shape == values.shape == (1, 1, keys.shape[2], 256)
        and 0 < keys.shape[2] <= 512
        and keys.dtype == values.dtype == mx.bfloat16
    )


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="spark3_swa_decode_gated_writeback",
        input_names=["queries", "keys", "values", "gates"],
        output_names=["out"],
        header="#include <metal_simdgroup>\n",
        source=_SOURCE,
        compile_options={"math_mode": "safe"},
    )


def gated_decode(queries, keys, values, gate_logits):
    """Write one token in O projection layout with BF16 attention and gate rounding."""
    return _kernel()(
        inputs=[queries, keys, values, gate_logits],
        grid=(16 * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(1, 1, 4096)],
        output_dtypes=[mx.bfloat16],
    )[0]
