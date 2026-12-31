"""Sanity checks for correlation-aware Monte Carlo comparisons."""

import numpy as np
import pytest

from .mean_uncertainty import contrast, covariance_of_mean, threshold


def test_block_means_run_inside_chains():
    rng = np.random.default_rng(234)
    a = rng.normal(size=(24, 4, 6))
    b = rng.normal(size=a.shape)
    batches = np.stack([a[t : t + 6, c].mean(0) for c in range(4) for t in range(0, 24, 6)])
    expected = np.cov(batches, rowvar=False) / 16
    np.testing.assert_allclose(covariance_of_mean(a, 6), expected)
    diff, left = contrast(a + b, a, 6, True)
    np.testing.assert_allclose(diff, b.mean((0, 1)))
    np.testing.assert_allclose(left, covariance_of_mean(b, 6))
    _, right = contrast(a, b, 6, False)
    np.testing.assert_allclose(right, expected + covariance_of_mean(b, 6))
    with pytest.raises(ValueError):
        covariance_of_mean(a, 7)
    with pytest.raises(ValueError):
        contrast(a, b[:12], 6, True)


def test_simultaneous_gaussian_limits():
    x = np.random.default_rng(12).normal(size=(80000, 2))
    cov = np.array([[9, 5.999], [5.999, 4]])
    assert threshold(cov, x) == pytest.approx(1.97, abs=0.03)
    assert threshold(np.diag([9, 4]), x) == pytest.approx(2.236, abs=0.03)
    with pytest.raises(ValueError):
        threshold(np.zeros((2, 2)), x)
