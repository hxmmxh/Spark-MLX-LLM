"""Spark3 QSA index compression and attention over selected main KV rows."""

import mlx.core as mx
from mlx import nn

from .mrope import MultimodalRoPE
from .ops import _qsa_query, _qsa_score, _qsa_sdpa, _qsa_vector
from .ops._qsa_topk import select_blocks, select_decode_blocks


# Minimum main KV length, row limit for 256..512 queries, row limit for L > 512.
_PREFILL_ROW_LIMITS = (
    (72 * 1024, 24, 24),
    (64 * 1024, 16, 16),
    (56 * 1024, 24, 16),
    (48 * 1024, 24, 36),
    (32 * 1024, 32, 64),
    (16 * 1024, 24, 64),
    (4 * 1024, 64, 44),
)


# Minimum KV length, then (query rows, KV tokens per partition) for
# 256..512 queries and for larger chunks. Indexed by main attention head count.
_SMALL_PREFILL_GEOMETRY = {
    8: (
        (128 * 1024, (256, 544), (64, 416)),
        (96 * 1024, (96, 544), (64, 416)),
        (80 * 1024, (96, 416), (96, 416)),
        (64 * 1024, (192, 544), (64, 416)),
        (32 * 1024, (64, 416), (64, 416)),
        (8 * 1024, (64, 416), (72, 416)),
        (0, (64, 416), (96, 416)),
    ),
    16: (
        (128 * 1024, (256, 352), (64, 544)),
        (96 * 1024, (24, 416), (64, 416)),
        (80 * 1024, (96, 416), (88, 576)),
        (64 * 1024, (96, 416), (64, 416)),
        (32 * 1024, (64, 416), (64, 416)),
        (8 * 1024, (64, 416), (96, 416)),
        (4 * 1024, (64, 416), (128, 544)),
        (0, (64, 416), (96, 416)),
    ),
}


class QSAIndexer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.head_dim = args.indexer_head_dim
        self.use_block_attention = getattr(args, "qsa_block_attention", False)
        self.ratio = args.indexer_compress_ratio
        self.block_budget = args.indexer_budget // self.ratio
        self.q_size = self.n_heads * self.head_dim
        self.index_qk_proj = nn.Linear(
            args.hidden_size, self.q_size + self.head_dim, bias=False
        )
        self.q_layernorm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_layernorm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)

    def project_queries(self, x, rope, offset, positions, projected=None):
        # A CED consumer reads only the Q rows of its own fused checkpoint weight.
        if projected is None:
            projected = x @ self.index_qk_proj.weight[: self.q_size].T
        if not self.training and (self.n_heads, self.head_dim) == (4, 128):
            fused = _qsa_query.normalize_and_rotate(
                projected, self.q_layernorm, rope, offset, positions
            )
            if fused is not None:
                return fused
        queries = self.q_layernorm(
            projected.reshape(*x.shape[:2], self.n_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        if isinstance(rope, MultimodalRoPE):
            queries = rope(queries, positions)
        else:
            queries = rope(queries, offset=offset)
        return queries.transpose(0, 2, 1, 3)

    def append_keys(self, raw, rope, offset, positions, cache):
        batch, _, dim = raw.shape
        ratio = self.ratio
        pending = offset % ratio
        use_mrope = isinstance(rope, MultimodalRoPE)
        first = offset - pending
        if offset and (
            cache is None
            or cache[0] is None
            or cache[0].shape[1] != offset // ratio
            or cache[1].shape[1] != pending
        ):
            raise ValueError(
                "Spark3 QSA requires index cache state matching the main KV offset"
            )
        if pending:
            raw = mx.concatenate((cache[1], raw), axis=1)
        if use_mrope and pending:
            positions = mx.concatenate(
                (cache[2].transpose(1, 0, 2), positions), axis=-1
            )

        blocks = raw.shape[1] // ratio
        end = blocks * ratio
        keys = cache[0] if offset else mx.zeros((batch, 0, dim), dtype=raw.dtype)
        if blocks:
            means = raw[:, :end].reshape(batch, blocks, ratio, dim).astype(mx.float32)
            means = means.mean(axis=2).astype(raw.dtype)
            compressed = self.k_layernorm(means)
            if use_mrope:
                compressed = rope(compressed[:, None], positions[..., :end:ratio])[:, 0]
            else:
                # Each pooled key rotates at the first token of its own block.
                starts = mx.tile(first + mx.arange(0, end, ratio), batch)
                compressed = rope(compressed.reshape(-1, 1, 1, dim), offset=starts)
                compressed = compressed.reshape(batch, blocks, dim)
            keys = (
                mx.concatenate((keys, compressed), axis=1)
                if keys.shape[1]
                else compressed
            )
        if cache is not None:
            cache[0] = keys
            cache[1] = mx.contiguous(raw[:, end:])
            cache[2] = (
                mx.contiguous(positions[..., end:].transpose(1, 0, 2))
                if use_mrope
                else mx.zeros((batch, 3, 0), dtype=mx.int32)
            )
        return keys

    def attend(self, queries, keys, values, index_queries, index_keys, offset, scale):
        if (
            self.use_block_attention
            and not self.training
            and _qsa_sdpa.supports(queries, keys, values, self.ratio, self.block_budget)
        ):
            return self._attend_blocks(
                queries, keys, values, index_queries, index_keys, offset, scale
            )
        return self._attend_gathered(
            queries, keys, values, index_queries, index_keys, offset, scale
        )

    def _attend_gathered(self, queries, keys, values, index_queries, index_keys, offset, scale):
        batch, heads, length, dim = queries.shape
        kv_heads = keys.shape[1]
        slots = self.block_budget * self.ratio + self.ratio - 1
        # Keep both the index scores and the gathered token KV bounded in prefill.
        elements_per_query = max(
            slots * kv_heads * dim, index_keys.shape[1] * self.n_heads
        )
        step = max(1, min(128, 2**20 // (batch * elements_per_query)))
        key_rows, value_rows = keys.transpose(0, 2, 1, 3), values.transpose(0, 2, 1, 3)
        batch_indices = mx.arange(batch)[:, None, None]
        outputs = []
        for start in range(0, length, step):
            stop = min(start + step, length)
            rows = stop - start
            positions = offset + mx.arange(start, stop)
            visible_keys = index_keys[:, : (offset + stop) // self.ratio]
            selected, valid = _select_tokens(
                index_queries[:, start:stop],
                visible_keys,
                positions,
                self.ratio,
                self.block_budget,
            )
            shape = (batch * rows, -1, kv_heads, dim)
            k = key_rows[batch_indices, selected].reshape(shape).transpose(0, 2, 1, 3)
            v = value_rows[batch_indices, selected].reshape(shape).transpose(0, 2, 1, 3)
            q = queries[:, :, start:stop].transpose(0, 2, 1, 3)
            q = q.reshape(batch * rows, heads, 1, dim)
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask=valid.reshape(batch * rows, 1, 1, -1)
            )
            outputs.append(out.reshape(batch, rows, heads, dim).transpose(0, 2, 1, 3))
        return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)

    def _attend_blocks(
        self, queries, keys, values, index_queries, index_keys, offset, scale
    ):
        length = queries.shape[2]
        # For a suffix, Top-K and attention can derive each row's position from
        # the cache shape. Skip padded IDs only when even the first row fills K.
        blocks = index_keys.shape[1]
        if (
            1 <= length <= 8
            and type(offset) is int
            and keys.shape[2] == offset + length
            and blocks == keys.shape[2] // 4
            and (offset + 1) // 4 >= self.block_budget
            and self.block_budget < blocks <= 32768
            and (queries.shape[1] != 8 or _qsa_vector.supported_architecture())
            and (self.n_heads, self.head_dim, self.ratio) == (4, 128, 4)
        ):
            scores = _qsa_score.score_blocks(index_queries, index_keys)
            selected = select_decode_blocks(scores, self.block_budget, tail=keys.shape[2] % 4)
            if queries.shape[1] == 8:
                return _qsa_vector.attention(queries, keys, values, selected, scale)
            return _qsa_sdpa.block_attention(
                queries, keys, values, selected, None, self.ratio, scale
            )
        if queries.shape[1] == 8 and length <= 8:
            return self._attend_gathered(
                queries, keys, values, index_queries, index_keys, offset, scale
            )
        row_limit, score_budget, tile = 8, 2**20, None
        heads = queries.shape[1]
        if (
            length >= 256 and heads in _SMALL_PREFILL_GEOMETRY
            and (self.n_heads, self.head_dim) == (4, 128)
        ):
            score_budget = 2**25
            for minimum, short_chunk, long_chunk in _SMALL_PREFILL_GEOMETRY[heads]:
                if keys.shape[2] >= minimum:
                    row_limit, tile = short_chunk if length <= 512 else long_chunk
                    break
        elif (
            length >= 256 and heads == 32
            and self.n_heads == 4 and self.head_dim == 128
        ):
            score_budget = 2**21
            cache_length = keys.shape[2]
            if cache_length >= 98_304:
                row_limit = 16
            elif cache_length >= 4096:
                score_budget = 2**22
                # Five 416-token partitions cover 2048 selected tokens plus the causal tail.
                tile = 416
                for minimum, short_rows, long_rows in _PREFILL_ROW_LIMITS:
                    if cache_length >= minimum:
                        row_limit = short_rows if length <= 512 else long_rows
                        break
            else:
                row_limit, tile = (12, 384) if length <= 512 else (16, 320)
        step = max(1, min(row_limit, score_budget // max(1, index_keys.shape[1] * self.n_heads)))
        outputs = []
        for start in range(0, length, step):
            stop = min(start + step, length)
            positions = offset + mx.arange(start, stop)
            visible_keys = index_keys[:, : (offset + stop) // self.ratio]
            selected, _ = _score_blocks(
                index_queries[:, start:stop],
                visible_keys,
                positions,
                self.ratio,
                self.block_budget,
                score_fn=_qsa_score.score_blocks,
            )
            outputs.append(
                _qsa_sdpa.block_attention(
                    queries[:, :, start:stop],
                    keys,
                    values,
                    selected,
                    positions,
                    self.ratio,
                    scale,
                    tile=tile,
                )
            )
        return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


def _native_scores(queries, keys):
    batch, length, heads, dim = queries.shape
    products = queries.astype(mx.float32).reshape(batch, length * heads, dim)
    products = products @ keys.astype(mx.float32).transpose(0, 2, 1)
    scores = mx.maximum(products.reshape(batch, length, heads, keys.shape[1]), 0).sum(
        axis=2
    )
    return scores * dim**-0.5


def _score_blocks(
    queries, keys, positions, ratio, block_budget, *, score_fn=_native_scores
):
    batch, length = queries.shape[:2]
    blocks = keys.shape[1]
    complete = (positions + 1) // ratio
    if blocks <= block_budget:
        # All complete blocks fit. Their scores cannot change which rows are read.
        selected = mx.broadcast_to(mx.arange(blocks), (batch, length, blocks))
    else:
        scores = score_fn(queries, keys)
        selected = select_blocks(scores, complete, block_budget)
    return selected, complete


def _select_tokens(queries, keys, positions, ratio, block_budget):
    selected, complete = _score_blocks(queries, keys, positions, ratio, block_budget)
    return _expand_blocks(selected, complete, positions, ratio)


def _expand_blocks(selected, complete, positions, ratio):
    batch, length, _ = selected.shape
    # Read selected complete blocks plus the causal prefix of the unfinished block.
    valid = selected < complete[:, None]
    rows = selected[..., None] * ratio + mx.arange(ratio)
    rows = rows.reshape(batch, length, -1)
    valid = mx.broadcast_to(valid[..., None], (*selected.shape, ratio)).reshape(
        rows.shape
    )
    tail = complete[:, None] * ratio + mx.arange(ratio - 1)
    tail = mx.broadcast_to(tail, (batch, length, ratio - 1))
    rows = mx.concatenate((rows, tail), axis=-1)
    valid = mx.concatenate((valid, tail <= positions[:, None]), axis=-1)
    return mx.where(valid, rows, 0), valid
