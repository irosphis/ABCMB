"""Checks independent of CUDA, cosmology libraries and mission data."""

import numpy as np

from research.planck.hmc.reference.spectral_shift import path_shifts


def test_normalized_path_with_changed_starting_endpoint():
    rng = np.random.default_rng(8635)
    x = rng.normal(size=(192, 6))
    terms = rng.normal(scale=.25, size=(len(x), 20))
    start = rng.normal(scale=.1, size=len(x))

    def expectation(logw):
        return np.average(x, axis=0, weights=np.exp(logw))

    shifts = path_shifts(x, terms, start)
    direct = expectation(start+terms.sum(-1))-expectation(start)
    np.testing.assert_allclose(shifts.sum(-1)*x.std(0, ddof=1), direct, atol=1.e-12)
    # A constant normalization of one term must not move any coordinate.
    np.testing.assert_allclose(path_shifts(x, terms+5., start-300.), shifts, atol=1.e-12)
    # Two proportional likelihood components must have proportional attributions.
    split = np.column_stack((terms[:, 0]*.25, terms[:, 0]*.75, terms[:, 1:]))
    result = path_shifts(x, split, start)
    np.testing.assert_allclose(result[:, 1], 3.*result[:, 0], atol=1.e-12)
    np.testing.assert_allclose(result[:, :2].sum(-1), shifts[:, 0], atol=1.e-12)
