"""Exact block selection for nonnegative FP32 QSA scores [batch, query, block]."""

from functools import cache

import mlx.core as mx

# One threadgroup selects a row (or a contiguous tile of a long row). Each
# histogram refines only the byte containing the kth score. An exact fit can
# terminate on a prefix: every entry in that bin is then a winner.
_SELECT = r"""
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
if (end <= K) {
    for (uint i = tid; i < K; i += THREADS) save(i, i);
    return;
}
if constexpr (K == 1) {
    uint best = 0, index = 0xffffffff;
    for (uint i = tid; i < end; i += THREADS) {
        uint key = as_type<uint>(src[i]);
        if (index == 0xffffffff || key > best) {
            best = key;
            index = i;
        }
    }
    threadgroup uint2 winners[THREADS / 32];
    uint key = simd_max(best);
    index = simd_min(best == key ? index : 0xffffffffu);
    if (lane == 0) winners[sg] = uint2(key, index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint2 pair = lane < THREADS / 32 ? winners[lane] : uint2(0, 0xffffffff);
        key = simd_max(pair.x);
        index = simd_min(pair.x == key ? pair.y : 0xffffffffu);
        if (lane == 0) save(0, index);
    }
    return;
}
threadgroup atomic_uint histogram[256];
threadgroup uint pivot_bin, in_bin;
uint prefix = 0, mask = 0, needed = K;
for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint bin = tid; bin < 256; bin += THREADS)
        atomic_store_explicit(&histogram[bin], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < end; i += THREADS) {
        uint key = as_type<uint>(src[i]);
        if ((key & mask) == prefix)
            atomic_fetch_add_explicit(&histogram[(key >> shift) & 255], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint high = 255 - lane * 8, sum = 0;
        for (uint j = 0; j < 8; ++j)
            sum += atomic_load_explicit(&histogram[high - j], memory_order_relaxed);
        uint preceding = simd_prefix_exclusive_sum(sum);
        if (preceding < needed && preceding + sum >= needed) {
            for (uint j = 0; j < 8; ++j) {
                uint count = atomic_load_explicit(&histogram[high - j], memory_order_relaxed);
                if (preceding + count >= needed) {
                    pivot_bin = high - j;
                    in_bin = needed - preceding;
                    break;
                }
                preceding += count;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= pivot_bin << shift;
    mask |= 255u << shift;
    needed = in_bin;
    uint count = atomic_load_explicit(&histogram[pivot_bin], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (needed == count) break;
}

// Prefix sums over contiguous input spans put strict winners first and admit
// cutoff ties in block order. No atomic append can change the winning set.
uint span = (end + THREADS - 1) / THREADS;
uint first = tid * span, stop = min(first + span, end);
uint greater = 0, equal = 0;
for (uint i = first; i < stop; ++i) {
    uint key = as_type<uint>(src[i]) & mask;
    greater += key > prefix;
    equal += key == prefix;
}
uint2 prior(simd_prefix_exclusive_sum(greater), simd_prefix_exclusive_sum(equal));
threadgroup uint2 offsets[THREADS / 32];
if (lane == 31) offsets[sg] = prior + uint2(greater, equal);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    uint2 v = lane < THREADS / 32 ? offsets[lane] : uint2(0);
    uint2 start(simd_prefix_exclusive_sum(v.x), simd_prefix_exclusive_sum(v.y));
    if (lane < THREADS / 32) offsets[lane] = start;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
prior += offsets[sg];
prior.y += K - needed;
for (uint i = first; i < stop; ++i) {
    uint key = as_type<uint>(src[i]) & mask;
    if (key > prefix) save(prior.x++, i);
    if (key == prefix && prior.y < K) save(prior.y++, i);
}
"""


@cache
def _kernel(stage):
    inputs = ["scores"] if stage in ("decode", "suffix") else ["scores", "complete"]
    outputs = ["indices"]
    visible = "width" if stage == "decode" else "complete[row % scores_shape[1]]"
    if stage == "suffix":
        visible = "(width * 4 + TAIL - scores_shape[1] + row + 1) / 4"
    setup = f"""
        const uint width = scores_shape[2];
        const uint row = threadgroup_position_in_grid.y;
        const uint visible = {visible};
        auto src = scores + size_t(row) * width;
        device uint* dst = indices + size_t(row) * K;
    """
    if stage == "partial":
        outputs.append("values")
        setup += """
            const uint tile = threadgroup_position_in_grid.x, base = tile * TILE;
            const uint limit = min(width, visible);
            const uint end = min(uint(TILE), max(limit, base) - base);
            src += base;
            size_t offset = (size_t(row) * threadgroups_per_grid.x + tile) * K;
            dst = indices + offset;
            auto save = [&](uint slot, uint i) {
                dst[slot] = base + i;
                values[offset + slot] = i < end ? src[i] : 0.0f;
            };
        """
    elif stage == "merge":
        inputs.append("block_ids")
        setup += """
            // Each full tile has K valid winners. Only the last visible tile
            // may have fewer. Equal scores retain index order within each tile.
            const uint end = min(width, (visible / TILE) * K + min(visible % TILE, uint(K)));
            auto save = [&](uint slot, uint i) { dst[slot] = block_ids[size_t(row) * width + i]; };
        """
    else:
        setup += """
            const uint end = min(width, visible);
            auto save = [&](uint slot, uint i) { dst[slot] = i; };
        """
    return mx.fast.metal_kernel(
        name=f"spark_qsa_topk_{stage}",
        input_names=inputs,
        output_names=outputs,
        source=setup + _SELECT,
    )


def select_blocks(scores, complete, k):
    """Return uint32 block indices; retain earliest blocks at a score tie.

    complete[q] specifies the visible prefix for every batch item. The caller
    masks padding indices when fewer than k blocks are visible.
    """
    b, q, n = scores.shape
    if mx.default_device() != mx.gpu or not mx.metal.is_available() or b * q == 0:
        ids = mx.arange(n).astype(mx.int64)
        rank = (scores.view(mx.int32).astype(mx.int64) << 32) | (0xFFFFFFFF - ids)
        rank = mx.where(ids < complete[:, None], rank, -1)
        return mx.argpartition(-rank, k - 1)[..., :k]

    threads = 256 if n <= 8192 or (k == 1 and b * q > 1) else 512
    tile = 8192
    # A second pass pays off when the per-tile winners substantially shrink
    # the merge input. Multiple query rows amortize dispatch at shorter widths.
    split = 1 < k <= 2048 and (n >= 131072 or (n >= 65536 and b * q >= 8 and k <= 512))
    count = (n + tile - 1) // tile if split else 1
    params = {
        "template": [("K", k), ("THREADS", threads), ("TILE", tile)],
        "threadgroup": (threads, 1, 1),
    }
    if count == 1:
        return _kernel("row")(
            inputs=[scores, complete],
            grid=(threads, b * q, 1),
            output_shapes=[(b, q, k)],
            output_dtypes=[mx.uint32],
            **params,
        )[0]

    partial_shape = (b, q, count * k)
    ids, values = _kernel("partial")(
        inputs=[scores, complete],
        grid=(threads * count, b * q, 1),
        output_shapes=[partial_shape, partial_shape],
        output_dtypes=[mx.uint32, mx.float32],
        **params,
    )
    return _kernel("merge")(
        inputs=[values, complete, ids],
        grid=(threads, b * q, 1),
        output_shapes=[(b, q, k)],
        output_dtypes=[mx.uint32],
        **params,
    )[0]


def select_decode_blocks(scores, k, *, tail=0):
    """Select visible 4-token blocks for the final 1..8 queries of a single cache."""
    _, rows, blocks = scores.shape
    threads = 256 if blocks <= 8192 else 512
    template = [("K", k), ("THREADS", threads), ("TILE", 8192)]
    if rows > 1:
        template.append(("TAIL", tail))
    return _kernel("decode" if rows == 1 else "suffix")(
        inputs=[scores],
        template=template,
        grid=(threads, rows, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(1, rows, k)],
        output_dtypes=[mx.uint32],
    )[0]
