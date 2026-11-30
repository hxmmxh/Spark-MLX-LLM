"""Add the attention residual and normalize a 2560-wide token row."""

from functools import cache

import mlx.core as mx

_SOURCE = r"""
constexpr uint width = 2560;
constexpr uint items = width / THREADS;
constexpr uint groups = THREADS / 32;
const uint row = threadgroup_position_in_grid.x;
const uint offset = row * width;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
threadgroup float partial[groups];
float values[items];
float sum = 0.0f;
#pragma clang loop unroll(full)
for (uint i = 0; i < items; ++i) {
    const uint col = NATIVE_ROUNDING ? tid * items + i : tid + i * THREADS;
    const T value = T(float(x[offset + col]) + float(attention[offset + col]));
    h[offset + col] = value;
    values[i] = float(value);
    sum += values[i] * values[i];
}
sum = simd_sum(sum);
if (lane == 0) partial[sg] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float total = simd_sum(lane < groups ? partial[lane] : 0.0f);
const float mean_square = total / float(width);
const float inverse = NATIVE_ROUNDING
    ? metal::precise::rsqrt(mean_square + 1e-6f)
    : metal::rsqrt(mean_square + 1e-6f);
#pragma clang loop unroll(full)
for (uint i = 0; i < items; ++i) {
    const uint col = NATIVE_ROUNDING ? tid * items + i : tid + i * THREADS;
    const float normalized = values[i] * inverse;
    if constexpr (NATIVE_ROUNDING) {
        // MLX rounds the normalized value before multiplying by the weight.
        z[offset + col] = T(float(T(normalized)) * float(weight[col]));
    } else {
        z[offset + col] = T(normalized * float(weight[col]));
    }
}
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="spark_text_add_rms",
        input_names=["x", "attention", "weight"],
        output_names=["h", "z"],
        source=_SOURCE,
        compile_options={"math_mode": "safe"},
    )


def add_rms(x, attention, weight, *, native_rounding):
    """Return the residual and RMSNorm for BF16 [1, tokens, 2560], epsilon 1e-6."""
    threads = 640 if native_rounding else 256
    return _kernel()(
        inputs=[x, attention, weight],
        template=[("T", x.dtype), ("THREADS", threads), ("NATIVE_ROUNDING", native_rounding)],
        grid=(x.shape[1] * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[x.shape, x.shape],
        output_dtypes=[x.dtype, x.dtype],
    )
