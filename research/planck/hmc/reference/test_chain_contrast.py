"""Check that correlated Monte Carlo errors use the original chain ordering."""

import numpy as np
import pytest

from reference.chain_contrast import joint, mean_covariance


def test_separate_batches_and_unit_invariance():
    gen = np.random.default_rng(8482)
    a = gen.normal(size=(64, 4, 27))
    b = gen.normal(size=(96, 8, 27))
    batches = np.array(
        [part.mean(0) for chain in a.transpose(1, 0, 2) for part in np.split(chain[:, :6], 4)]
    )
    np.testing.assert_allclose(mean_covariance(a, 16), np.cov(batches.T) / len(batches))
    original = joint(a, b, 8)
    a[..., 2] *= 100.0
    b[..., 2] *= 100.0
    scaled = joint(a, b, 8)
    assert original["squared_distance"] == pytest.approx(scaled["squared_distance"])
    assert original["mcse"][2] * 100 == pytest.approx(scaled["mcse"][2])
    with pytest.raises(ValueError):
        mean_covariance(a, 10)
    with pytest.raises(ValueError):
        mean_covariance(a, 32)
