from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from spark_mlx_llm._qsa import QSAIndexer, _native_scores, _score_blocks
from spark_mlx_llm.mrope import MultimodalRoPE
from spark_mlx_llm.ops import _qsa_query, _qsa_score


@pytest.fixture
def indexer():
    return QSAIndexer(
        SimpleNamespace(
            hidden_size=16,
            indexer_n_heads=4,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
            indexer_budget=2048,
            rms_norm_eps=1e-6,
        )
    ).eval()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal unavailable")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("rows", [1, 4, 8, 511, 512, 2047, 2048])
def test_query_fusion_preserves_queries_and_topk(indexer, dtype, multimodal, rows):
    rng = np.random.default_rng(621)
    rope = (
        MultimodalRoPE(64, 10000, [11, 11, 10], interleaved=True)
        if multimodal
        else nn.RoPE(64, base=10000)
    )
    with mx.stream(mx.gpu):
        indexer.q_layernorm.weight = mx.array(rng.uniform(0.5, 1.5, 128), dtype=dtype)
        # Match the token and batch strides of a joint index Q/K projection.
        projected = mx.array(rng.standard_normal((2, rows, 640)), dtype=dtype)[
            ..., :512
        ]
        x = mx.zeros((2, rows, 16), dtype=dtype)
        blocks, budget = (8193, 512) if rows == 1 else (67, 32)
        keys = mx.array(rng.standard_normal((2, blocks, 128)), dtype=dtype)
        offset = 32767
        steps = mx.arange(rows, dtype=mx.int32)
        starts = mx.array([[32767, 32765], [2000, 8000], [800, 3000]], dtype=mx.int32)
        positions = starts[:, :, None] + steps
        with patch.object(_qsa_query, "normalize_and_rotate", return_value=None):
            native = indexer.project_queries(x, rope, offset, positions, projected)
        with patch.object(_qsa_query, "_kernel", wraps=_qsa_query._kernel) as kernel:
            fused = indexer.project_queries(x, rope, offset, positions, projected)
        kernel.assert_called_once_with(multimodal)

        assert fused.dtype == native.dtype == dtype
        np.testing.assert_array_equal(
            np.asarray(fused.astype(mx.float32)), np.asarray(native.astype(mx.float32))
        )
        query_positions = offset + steps
        for score_fn in (_native_scores, _qsa_score.score_blocks):
            selected = [
                _score_blocks(q, keys, query_positions, 4, budget, score_fn=score_fn)[0]
                for q in (native, fused)
            ]
            np.testing.assert_array_equal(*map(np.asarray, selected))

        with patch.object(_qsa_query, "_kernel") as kernel:
            indexer.train()
            indexer.project_queries(x, rope, offset, positions, projected)
        kernel.assert_not_called()
