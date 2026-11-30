"""Two-pass BF16 GQA16 decode with a gated last store (M5 Pro, D=256).

The per-lane accumulation and reduction order follow MLX's sdpa_vector.h
(Copyright Apple Inc., MIT), including the intermediate BF16 rounding.
"""

from functools import cache

import mlx.core as mx

from ._head_gate import _GATE

_PARTIAL = r"""
const uint head = thread_position_in_threadgroup.y;
const uint lane = thread_index_in_simdgroup;
const uint part = threadgroup_position_in_grid.z;
const uint width = 256, components = 8, length = keys_shape[2];
float q[components], acc[components] = {};
for (uint i = 0; i < components; ++i)
    q[i] = 0.0625f * float(queries[head * width + lane * components + i]);
float peak = -FLT_MAX, total = 0.f;
auto update = [&](metal::vec<bfloat16_t, 8> k, metal::vec<bfloat16_t, 8> v) {
    float score = 0.f;
    for (uint i = 0; i < components; ++i) score += q[i] * float(k[i]);
    score = simd_sum(score);
    float next = max(peak, score), alpha = fast::exp(peak - next), p = fast::exp(score - next);
    peak = next;
    total = total * alpha + p;
    for (uint i = 0; i < components; ++i) acc[i] = acc[i] * alpha + p * float(v[i]);
};
auto load = [&](const device bfloat16_t* x, uint t) {
    return *reinterpret_cast<const device metal::vec<bfloat16_t, 8>*>(x + t*width + lane*components);
};
uint t = part;
for (; t + 3 * PARTS < length; t += 4 * PARTS) {
    metal::vec<bfloat16_t, 8> k[4], v[4];
    for (uint j = 0; j < 4; ++j) k[j] = load(keys, t + j * PARTS);
    for (uint j = 0; j < 4; ++j) v[j] = load(values, t + j * PARTS);
    for (uint j = 0; j < 4; ++j) update(k[j], v[j]);
}
for (; t < length; t += PARTS) update(load(keys, t), load(values, t));
uint row = head * PARTS + part;
if (lane == 0) { sums[row] = total; peaks[row] = peak; }
for (uint i = 0; i < components; ++i)
    partials[row * width + lane * components + i] = bfloat16_t(acc[i]);
"""

_MERGE = r"""
const uint head = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint row = head * PARTS;
float peak = -FLT_MAX;
for (uint p = lane; p < PARTS; p += 32) peak = max(peak, peaks[row+p]);
peak = simd_max(peak);
float total = 0.f;
for (uint p = lane; p < PARTS; p += 32) total += fast::exp(peaks[row+p]-peak) * sums[row+p];
total = simd_sum(total);
float acc[8] = {};
for (uint p = sg; p < PARTS; p += 32) {
    float alpha = fast::exp(peaks[row+p] - peak);
    for (uint i = 0; i < 8; ++i) acc[i] += alpha * float(partials[(row+p)*256+lane*8+i]);
}
threadgroup float scratch[1024];
float gate = float(head_gate(gates[head]));
for (uint i = 0; i < 8; ++i) {
    scratch[lane*32+sg] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = simd_sum(scratch[sg*32+lane]);
    if (lane == 0) out[head*256+sg*8+i] = bfloat16_t(float(bfloat16_t(value / total)) * gate);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@cache
def _kernels():
    return (
        mx.fast.metal_kernel(
            name="spark_gqa16_decode_partial",
            input_names=["queries", "keys", "values"],
            output_names=["partials", "sums", "peaks"],
            source=_PARTIAL,
        ),
        mx.fast.metal_kernel(
            name="spark_gqa16_decode_gated_merge",
            input_names=["partials", "sums", "peaks", "gates"],
            output_names=["out"],
            header=_GATE,
            source=_MERGE,
        ),
    )


def decode(queries, keys, values, gates):
    parts = 64 if keys.shape[2] == 1024 else 128
    partial, merge = _kernels()
    intermediates = partial(
        inputs=[queries, keys, values],
        template=[("PARTS", parts)],
        grid=(32, 16, parts),
        threadgroup=(32, 16, 1),
        output_shapes=[(16, parts, 256), (16, parts), (16, parts)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
    )
    return merge(
        inputs=[*intermediates, gates],
        template=[("PARTS", parts)],
        grid=(16 * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(1, 1, 4096)],
        output_dtypes=[mx.bfloat16],
    )[0]
