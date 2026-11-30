"""Standalone QSA block scoring with a fused Metal matrix path."""

from functools import cache

import mlx.core as mx

_HEADER = r"""
#include <metal_simdgroup_matrix>

inline float qsa_relu(float x) {
    return x > 0.0f || isnan(x) ? x : 0.0f;
}
"""

_SOURCE = r"""
constexpr uint QUERIES_PER_TILE = 8 / HEADS;
const uint block_start = (thread_position_in_grid.x / 32) * 8;
const uint blocks = keys_shape[1];
if (block_start >= blocks) return;

const uint lane = thread_index_in_simdgroup;
// MLX Steel's 8x8 fragment assigns two consecutive columns to each lane.
const uint fragment_row = ((lane / 4) & 4) + ((lane / 2) % 4);
const uint fragment_col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
const uint row = thread_position_in_grid.y * QUERIES_PER_TILE + fragment_row / HEADS;
const uint head = fragment_row % HEADS;
const uint batch = thread_position_in_grid.z;
const uint block = block_start + fragment_col;
const uint query_count = queries_shape[1];
const bool row_valid = row < query_count;
const bool block0_valid = block < blocks, block1_valid = block + 1 < blocks;
const long q_base = long(batch) * queries_strides[0] + long(row) * queries_strides[1]
                    + long(head) * queries_strides[2];
const long k_base = long(batch) * keys_strides[0] + long(block) * keys_strides[1];

auto dots = make_filled_simdgroup_matrix<float, 8>(0.0f);
#pragma unroll
for (uint feature = 0; feature < DIM; feature += 8) {
    simdgroup_matrix<T, 8, 8> query, key;
    const long q_offset = q_base + long(feature + fragment_col) * queries_strides[3];
    const long k_offset = k_base + long(feature + fragment_row) * keys_strides[2];
    query.thread_elements()[0] = row_valid ? queries[q_offset] : T(0);
    query.thread_elements()[1] = row_valid ? queries[q_offset + queries_strides[3]] : T(0);
    key.thread_elements()[0] = block0_valid ? keys[k_offset] : T(0);
    key.thread_elements()[1] = block1_valid ? keys[k_offset + keys_strides[1]] : T(0);
    simdgroup_multiply_accumulate(dots, query, key, dots);
}

float score0 = qsa_relu(dots.thread_elements()[0]);
float score1 = qsa_relu(dots.thread_elements()[1]);
// Fragment row bits 0, 1 and 2 map to SIMD lane bits 1, 2 and 4.
score0 += simd_shuffle_xor(score0, 2);
score1 += simd_shuffle_xor(score1, 2);
if constexpr (HEADS >= 4) {
    score0 += simd_shuffle_xor(score0, 4);
    score1 += simd_shuffle_xor(score1, 4);
}
if constexpr (HEADS == 8) {
    score0 += simd_shuffle_xor(score0, 16);
    score1 += simd_shuffle_xor(score1, 16);
}
if (row_valid && head == 0) {
    const size_t base = (size_t(batch) * query_count + row) * blocks + block;
    if (block0_valid) scores[base] = score0 * scale;
    if (block1_valid) scores[base + 1] = score1 * scale;
}
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="spark_qsa_block_scores",
        input_names=["queries", "keys", "scale"],
        output_names=["scores"],
        header=_HEADER,
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


def score_blocks(queries, keys):
    """Return FP32 scores [B, M, N] for Q [B, M, H, D] and block K [B, N, D].

    Scores are the sum of ReLU of each head's dot product, scaled by D**-0.5.
    Metal fuses the score calculation for matched BF16 or FP16 inputs, 2, 4
    or 8 query heads and supported head widths. Other shapes use MLX ops.
    """
    if queries.ndim != 4 or keys.ndim != 3:
        raise ValueError("QSA scores require Q [B, M, H, D] and block K [B, N, D]")
    batch, rows, heads, dim = queries.shape
    blocks = keys.shape[1]
    if keys.shape != (batch, blocks, dim) or not heads or not dim:
        raise ValueError(
            "QSA score shapes require matching batch and nonempty head dimensions"
        )
    if not (
        mx.issubdtype(queries.dtype, mx.floating)
        and mx.issubdtype(keys.dtype, mx.floating)
    ):
        raise TypeError("QSA scoring requires floating-point inputs")

    output_shape = (batch, rows, blocks)
    if not (batch and rows and blocks):
        return mx.zeros(output_shape, dtype=mx.float32)

    scale = dim**-0.5
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and queries.dtype == keys.dtype
        and queries.dtype in (mx.bfloat16, mx.float16)
        and heads in (2, 4, 8)
        and dim in (8, 16, 32, 64, 128)
    ):
        queries_per_tile = 8 // heads
        groups = (blocks + 31) // 32  # Four 8-block SIMD tiles per threadgroup.
        return _kernel()(
            inputs=[queries, keys, scale],
            template=[("T", queries.dtype), ("HEADS", heads), ("DIM", dim)],
            grid=(
                groups * 128,
                (rows + queries_per_tile - 1) // queries_per_tile,
                batch,
            ),
            threadgroup=(128, 1, 1),
            output_shapes=[output_shape],
            output_dtypes=[mx.float32],
        )[0]

    q = queries.astype(mx.float32).reshape(batch, rows * heads, dim)
    dots = q @ keys.astype(mx.float32).transpose(0, 2, 1)
    return mx.maximum(dots.reshape(batch, rows, heads, blocks), 0).sum(axis=2) * scale
