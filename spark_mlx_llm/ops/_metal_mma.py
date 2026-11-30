"""Shared Metal TensorOps fragments and device capability check."""

from functools import cache
from platform import mac_ver

import mlx.core as mx

WIDE_MMA32 = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// The fragment layout follows MLX steel/gemm/nax.h (Apple Inc., MIT).
// A 16x16 matrix fragment maps two groups of four elements to each lane.
template <typename T> using Frag = metal::vec<T, 8>;

// The 32-wide reduction pairs adjacent 16x16 K fragments per TensorOps call.
template <typename T, bool Transpose>
inline void wide_mma32(
    thread Frag<float>& c0, thread Frag<float>& c1,
    const thread Frag<T>& a0, const thread Frag<T>& a1,
    const thread Frag<T>& b00, const thread Frag<T>& b01,
    const thread Frag<T>& b10, const thread Frag<T>& b11
) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, Transpose, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<T, T, float>();
    auto right = op.template get_right_input_cooperative_tensor<T, T, float>();
    auto dst = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        left[i] = a0[i];
        left[8 + i] = a1[i];
        right[i] = b00[i];
        right[8 + i] = b01[i];
        right[16 + i] = b10[i];
        right[24 + i] = b11[i];
        dst[i] = c0[i];
        dst[8 + i] = c1[i];
    }
    op.run(left, right, dst);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        c0[i] = dst[i];
        c1[i] = dst[8 + i];
    }
}
"""


@cache
def supports_m5_tensor_ops():
    """TensorOps launch policy tuned for the Apple M5 GPU family."""
    if not mx.metal.is_available():
        return False
    try:
        release = tuple(map(int, mac_ver()[0].split(".")[:2]))
        mlx_version = tuple(map(int, mx.__version__.split(".")[:3]))
    except ValueError:
        return False
    return (
        release >= (26, 2)
        and mlx_version >= (0, 32, 4)
        and mx.device_info(mx.gpu).get("architecture", "").startswith("applegpu_g17")
    )
