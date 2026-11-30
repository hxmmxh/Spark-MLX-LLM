import mlx.core as mx
import numpy as np
import pytest

from spark_mlx_llm.ops._qsa_topk import select_blocks


@pytest.mark.parametrize("device", [mx.cpu, mx.gpu], ids=["cpu", "metal"])
@pytest.mark.parametrize(
    "n,k", [(2, 1), (513, 512), (8193, 32), (65536, 1), (65537, 128), (131073, 2048)]
)
def test_causal_topk_and_cutoff_ties(device, n, k):
    if device == mx.gpu and not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    with mx.stream(device):
        visible = np.minimum([0, k - 1, k, k + 1, 8191, 8193, n - 1, n], n)
        rng = np.random.default_rng(19)
        scores = rng.integers(0, 7, size=(2, len(visible), n)).astype(np.float32)
        scores[0, -1, :] = 0
        scores[1, -1, ::257] = np.inf
        # Pass a noncontiguous view and give individual batch items different ties.
        x = mx.array(scores)[..., ::-1]
        scores = scores[..., ::-1]
        got = np.asarray(select_blocks(x, mx.array(visible, mx.int32), k))
        assert got.dtype == np.uint32 and got.shape == (2, len(visible), k)
        for row, end in enumerate(visible):
            expected = np.argsort(-scores[:, row, :end], kind="stable")[:, :k]
            for b, selected in enumerate(got[:, row]):
                assert np.max(selected) < n
                assert np.unique(selected).size == k
                np.testing.assert_array_equal(
                    np.sort(selected[selected < end]), np.sort(expected[b])
                )
