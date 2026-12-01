"""Spark3 QSA index compression and attention over selected main KV rows."""

import mlx.core as mx
from mlx import nn

from .mrope import MultimodalRoPE
from .ops import _qsa_query, _qsa_score, _qsa_sdpa
from .ops._qsa_topk import select_blocks, select_decode_blocks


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
        # A final single-token query sees every complete block in this KV cache.
        # CED slices that expose a shorter prefix keep the general causal path.
        blocks = index_keys.shape[1]
        if (
            length == 1 and queries.shape[1] == 16 and type(offset) is int
            and keys.shape[2] == offset + 1 and blocks == (offset + 1) // self.ratio
            and self.block_budget < blocks and keys.shape[2] <= 17 * 1024
            and (self.n_heads, self.head_dim) == (4, 128)
        ):
            scores = _qsa_score.score_blocks(index_queries, index_keys)
            selected = select_decode_blocks(scores, self.block_budget)
            return _qsa_sdpa.block_attention(
                queries, keys, values, selected, None, self.ratio, scale
            )
        # The fused kernel reads the cache directly. Bound the score tensor
        # and keep at most eight rows of split-softmax partials live per call.
        step = max(1, min(8, 2**20 // max(1, index_keys.shape[1] * self.n_heads)))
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
