"""Check grouped uncertainty estimates on a deliberately correlated correction."""

import numpy as np
import pytest

from reference.paired_means import estimate


def test_full_pair_matches_direct_weighting():
    rng = np.random.default_rng(8248)
    values = rng.normal(size=(9, 11, 4))
    odds = -0.9 * values[..., 1] ** 2
    expected = np.average(values.reshape(-1, 4), weights=np.exp(odds.ravel()), axis=0)
    mu, shift, result, error, covariance, kish = estimate(values, values, odds)
    np.testing.assert_allclose(result, expected, atol=1e-14)
    np.testing.assert_allclose(shift, result - mu, atol=1e-14)
    np.testing.assert_allclose(error[2] ** 2, error[0] ** 2 + error[1] ** 2 + 2 * covariance)
    assert covariance[1] < 0 and 0 < kish < 1


def test_constant_weight_conserves_full_estimate():
    rng = np.random.default_rng(314)
    xs = rng.normal(size=(80, 16, 5))
    x = xs[::8]
    mu, shift, predicted, error, covariance, kish = estimate(xs, x, np.ones(x.shape[:2]))
    np.testing.assert_allclose(mu, predicted, atol=1e-15)
    np.testing.assert_allclose(shift, 0.0, atol=1e-15)
    np.testing.assert_allclose(covariance, 0.0, atol=1e-15)
    np.testing.assert_allclose(error[2], xs.mean(axis=0).std(axis=0, ddof=1) / 4)
    assert kish == 1
    weights = np.zeros(x.shape[:2])
    weights[:, 2] = 1000
    with pytest.raises(ValueError, match="collapse"):
        estimate(xs, x, weights)


def test_statistics_at_different_skies():
    x = np.arange(24, dtype=np.float64).reshape(3, 4, 2)
    y = x[::2]
    z = y + np.array([1.0, -0.75])
    ratio = np.linspace(-0.4, 0.4, 8).reshape(2, 4)
    avg, move, out, errors, _, _ = estimate(x, y, ratio, destination=z)
    target = np.average(z.reshape(-1, 2), axis=0, weights=np.exp(ratio).ravel())
    np.testing.assert_allclose(move, target - y.mean((0, 1)))
    np.testing.assert_allclose(out, avg + move)
    assert np.isfinite(errors).all()
    with pytest.raises(ValueError):
        estimate(x, y, ratio, destination=z[:1])
    with pytest.raises(ValueError):
        estimate(x, y, ratio, destination=z * np.nan)
