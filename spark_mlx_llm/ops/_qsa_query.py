"""Fused RMSNorm and partial RoPE for Spark3 index queries."""

from functools import cache
from math import log2

import mlx.core as mx
from mlx import nn

from ..mrope import MultimodalRoPE

_NORM = r"""
const uint lane = thread_index_in_simdgroup;
const uint head = thread_position_in_grid.x / 32;
const uint row = thread_position_in_grid.y;
const uint batch = thread_position_in_grid.z;
const uint first = lane * 4;
const long src = long(batch) * projected_strides[0] + long(row) * projected_strides[1];
const size_t dst = ((size_t(batch) * projected_shape[1] + row) * 4 + head) * 128;

// Use the native RMSNorm reduction layout and preserve both dtype roundings.
float values[4];
float sum = 0.0f;
#pragma unroll
for (uint i = 0; i < 4; ++i) {
    const uint col = first + i;
    values[i] = float(projected[src + long(head * 128 + col) * projected_strides[2]]);
    sum += values[i] * values[i];
}
const float inv_rms = metal::precise::rsqrt(simd_sum(sum) / 128.0f + eps);
"""

_ROTATE = r"""
#pragma unroll
for (uint i = 0; i < 4; ++i) {
    const uint col = first + i;
    const T normalized = T(weight[long(col) * weight_strides[0]] * T(values[i] * inv_rms));
    const float value = float(normalized);
    // Lanes 0..7 and 8..15 hold the paired halves of the first 64 channels.
    const float partner = simd_shuffle_xor(value, 8);
    if (col < 64) {
        const uint pair = col % 32;
        ROTATION
        {
            CONTRACT
            output[dst + col] = T(col < 32 ? value * cosine - partner * sine
                                          : partner * sine + value * cosine);
        }
    } else {
        output[dst + col] = normalized;
    }
}
"""

_ROPE = r"""
const float angle = (scale * float(offset + int(row))) *
                    metal::exp2(-float(pair) / 32.0f * log2_base);
const float cosine = metal::fast::cos(angle);
const float sine = metal::fast::sin(angle);
"""

_MROPE = r"""
const long axis = long(axes[pair]);
const long pos = axis * positions_strides[0] + long(batch) * positions_strides[1]
                 + long(row) * positions_strides[2];
const float angle = float(positions[pos]) * frequencies[pair];
const float cosine = metal::cos(angle);
const float sine = metal::sin(angle);
"""


@cache
def _kernel(multimodal):
    rope_inputs = (
        ["positions", "axes", "frequencies"]
        if multimodal
        else ["offset", "scale", "log2_base"]
    )
    rotation = _MROPE if multimodal else _ROPE
    # MLX mRoPE computes the products and sums as separate FP32 operations.
    contract = "#pragma clang fp contract(off)" if multimodal else ""
    source = _NORM + _ROTATE.replace("ROTATION", rotation).replace("CONTRACT", contract)
    return mx.fast.metal_kernel(
        name="spark_qsa_query_rms_mrope" if multimodal else "spark_qsa_query_rms_rope",
        input_names=["projected", "weight", "eps", *rope_inputs],
        output_names=["output"],
        source=source,
        ensure_row_contiguous=False,
    )


def normalize_and_rotate(projected, norm, rope, offset, positions):
    """Return [B, M, 4, 128] index queries or defer to the original MLX path."""
    if projected.ndim != 3:
        return None
    batch, rows, width = projected.shape
    if (
        not batch
        or not rows
        or width != 512
        or projected.dtype not in (mx.bfloat16, mx.float16)
        or norm.weight.dtype != projected.dtype
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return None

    multimodal = type(rope) is MultimodalRoPE
    if multimodal and rope.dims == 64:
        if (
            positions is None
            or positions.shape != (3, batch, rows)
            or positions.dtype != mx.int32
        ):
            return None
        rope_inputs = [positions, rope._axes, rope._frequencies]
    elif type(rope) is nn.RoPE and rope.dims == 64 and not rope.traditional:
        if type(offset) is not int or not 0 <= offset <= 2**31 - rows:
            return None
        rope_inputs = [offset, rope.scale, log2(rope.base)]
    else:
        return None

    return _kernel(multimodal)(
        inputs=[projected, norm.weight, norm.eps, *rope_inputs],
        template=[("T", projected.dtype)],
        grid=(4 * 32, rows, batch),
        threadgroup=(32 if rows <= 8 else 128, 1, 1),
        output_shapes=[(batch, rows, 4, 128)],
        output_dtypes=[projected.dtype],
    )[0]
