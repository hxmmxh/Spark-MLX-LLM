"""Indexed single-KV-head decode with MLX's two-pass vector reduction order.

The 8-head M5 Pro/Max path uses 128 interleaved partitions over 2051 slots.
Each SIMD group computes a dot product in FP32. Match MLX's BF16 rounding
of each partition's numerator before the second pass (MLX, Apple Inc., MIT).
"""

from functools import cache

import mlx.core as mx


_PARTIAL = r"""
const uint lane = thread_index_in_simdgroup, head = thread_position_in_threadgroup.y;
const uint row = threadgroup_position_in_grid.y, part = threadgroup_position_in_grid.z;
const uint last = keys_shape[2] - q_shape[2] + row;
const uint selected_tokens = ids_shape[2] * 4;
const uint record = (row * 8 + head) * PARTS + part;
const long q_base = head * q_strides[1] + row * q_strides[2];

// Specialize the full inner loop when Q/K/V have contiguous features.
float out[8] = {0}, high = -MAXFLOAT, sum = 0;
auto attend = [&](long q_step, long k_step, long v_step) {
    float query[8];
#pragma unroll
    for (uint i = 0; i < 8; ++i)
        query[i] = float(scale) * float(q[q_base + (lane * 8 + i) * q_step]);
    for (uint slot = part; slot < selected_tokens + 3; slot += PARTS) {
        uint token;
        if (slot < selected_tokens) {
            token = ids[row * ids_strides[1] + (slot / 4) * ids_strides[2]] * 4 + slot % 4;
        } else {
            token = ((last + 1) / 4) * 4 + slot - selected_tokens;
            if (token > last) continue;
        }
        const long k_base = token * keys_strides[2] + lane * 8 * k_step;
        const long v_base = token * values_strides[2] + lane * 8 * v_step;
        float score = 0;
#pragma unroll
        for (uint i = 0; i < 8; ++i)
            score += query[i] * float(keys[k_base + i * k_step]);
        score = simd_sum(score);
        float next = max(high, score);
        float factor = fast::exp(high - next), weight = fast::exp(score - next);
        high = next;
        sum = sum * factor + weight;
#pragma unroll
        for (uint i = 0; i < 8; ++i)
            out[i] = out[i] * factor + weight * float(values[v_base + i * v_step]);
    }
};
if (q_strides[3] == 1 && keys_strides[3] == 1 && values_strides[3] == 1)
    attend(1, 1, 1);
else
    attend(q_strides[3], keys_strides[3], values_strides[3]);
if (lane == 0) {
    sums[record] = sum;
    maxs[record] = high;
}
#pragma unroll
for (uint i = 0; i < 8; ++i) partial[record * 256 + lane * 8 + i] = T(out[i]);
"""

_MERGE = r"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.y, head = threadgroup_position_in_grid.z;
const uint base = (row * 8 + head) * PARTS;
float high = -MAXFLOAT, sum = 0, acc[8] = {0};
threadgroup float transpose[32 * 32];
for (uint p = lane; p < PARTS; p += 32) high = max(high, maxs[base + p]);
high = simd_max(high);
for (uint p = lane; p < PARTS; p += 32) sum += fast::exp(maxs[base + p] - high) * sums[base + p];
sum = simd_sum(sum);
for (uint p = sg; p < PARTS; p += 32) {
    float factor = fast::exp(maxs[base + p] - high);
#pragma unroll
    for (uint i = 0; i < 8; ++i) acc[i] += factor * float(partial[(base + p) * 256 + lane * 8 + i]);
}
#pragma unroll
for (uint i = 0; i < 8; ++i) {
    transpose[lane * 32 + sg] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = simd_sum(transpose[sg * 32 + lane]);
    if (lane == 0) out[(head * partial_shape[0] + row) * 256 + sg * 8 + i] = T(value / sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@cache
def supported_architecture():
    return mx.device_info(mx.gpu).get("architecture", "").endswith(("s", "d"))


@cache
def _kernels():
    partial = mx.fast.metal_kernel(
        name="spark_qsa_indexed_vector",
        input_names=["q", "keys", "values", "ids", "scale"],
        output_names=["partial", "sums", "maxs"],
        ensure_row_contiguous=False,
        source=_PARTIAL,
    )
    merge = mx.fast.metal_kernel(
        name="spark_qsa_indexed_vector_merge",
        input_names=["partial", "sums", "maxs"],
        output_names=["out"],
        source=_MERGE,
    )
    return partial, merge


def attention(q, keys, values, ids, scale):
    """Read 512 complete causal blocks plus the visible tail for each suffix row."""
    _, heads, rows, dim = q.shape
    parts = 128
    template = [("T", q.dtype), ("PARTS", parts)]
    shape = (rows, heads, parts)
    partial, merge = _kernels()
    buffers = partial(
        inputs=[q, keys, values, ids, scale],
        template=template,
        grid=(32, heads * rows, parts),
        threadgroup=(32, heads, 1),
        output_shapes=[(*shape, dim), shape, shape],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
    )
    return merge(
        inputs=buffers,
        template=template,
        grid=(1024, rows, heads),
        threadgroup=(1024, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
