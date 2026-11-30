import mlx.core as mx
import numpy as np
import pytest

from spark_mlx_llm.ops._qsa_score import score_blocks
from spark_mlx_llm.ops._qsa_topk import select_blocks


def reference(queries, keys):
    q = np.asarray(queries.astype(mx.float32))
    k = np.asarray(keys.astype(mx.float32))
    dots = np.einsum("bmhd,bnd->bmhn", q, k)
    return np.maximum(dots, 0).sum(axis=2) * q.shape[-1] ** -0.5


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal unavailable")
@pytest.mark.parametrize(
    "rows,heads,dim,blocks,dtype",
    [
        (1, 2, 8, 7, mx.bfloat16),
        (4, 2, 16, 33, mx.bfloat16),
        (8, 8, 64, 129, mx.bfloat16),
        (511, 4, 64, 37, mx.bfloat16),
        (512, 4, 32, 129, mx.bfloat16),
        (2047, 4, 64, 65, mx.bfloat16),
        (2048, 4, 32, 65, mx.bfloat16),
        (5, 4, 128, 19, mx.float16),
    ],
)
def test_metal_qsa_scores_and_topk(rows, heads, dim, blocks, dtype):
    rng = np.random.default_rng(31)
    queries = rng.standard_normal((2, heads, rows, dim), dtype=np.float32)
    keys = rng.standard_normal((2, 2 * blocks, dim), dtype=np.float32)
    with mx.stream(mx.gpu):
        # Exercise head-major query views and reversed, strided cached keys.
        q = mx.array(queries).astype(dtype).transpose(0, 2, 1, 3)[..., ::-1]
        k = mx.array(keys).astype(dtype)[:, ::-2]
        result = score_blocks(q, k)
        expected = reference(q, k)
        assert result.dtype == mx.float32
        np.testing.assert_allclose(np.asarray(result), expected, atol=4e-6, rtol=3e-6)
        visible = mx.array(np.resize([blocks - 2, blocks], rows), dtype=mx.uint32)
        selected = select_blocks(result, visible, 2)
        expected_selected = select_blocks(mx.array(expected), visible, 2)
        np.testing.assert_array_equal(
            np.sort(np.asarray(selected), axis=-1),
            np.sort(np.asarray(expected_selected), axis=-1),
        )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal unavailable")
def test_metal_qsa_score_relu_precedes_head_sum():
    with mx.stream(mx.gpu):
        q = mx.array([[[[3] * 8, [-2] * 8], [[-3] * 8, [-2] * 8]]], dtype=mx.float16)
        k = mx.ones((1, 1, 8), dtype=mx.float16)
        expected = np.array([[[24 * 8**-0.5], [0]]], dtype=np.float32)
        np.testing.assert_allclose(np.asarray(score_blocks(q, k)), expected, atol=1e-6)


def test_qsa_score_cpu_and_empty_inputs():
    with mx.stream(mx.cpu):
        q = mx.arange(30).reshape(1, 2, 3, 5).astype(mx.float32) - 15
        k = mx.arange(20).reshape(1, 4, 5).astype(mx.float32) - 10
        np.testing.assert_allclose(np.asarray(score_blocks(q, k)), reference(q, k))
        empty = score_blocks(q, k[:, :0])
        assert empty.shape == (1, 2, 0)
        assert empty.dtype == mx.float32
