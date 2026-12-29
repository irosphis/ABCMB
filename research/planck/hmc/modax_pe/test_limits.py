"""Monte Carlo errors for the reported Planck quantiles."""

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from reference.limits import LEVELS, contrast, quantile_errors, run
from reference.samples import NAMES


def test_normal_quantile_and_effective_count():
    raw = np.random.default_rng(6027).normal(size=(8192, 8))
    base = quantile_errors(raw)
    copies = quantile_errors(np.repeat(raw, 3, axis=0))
    for a, b, q in zip(base, copies, LEVELS, strict=True):
        assert a["q"] == q
        np.testing.assert_allclose(a["estimate"], np.quantile(raw, q))
        # The independent-sample asymptotic standard deviation for a normal quantile.
        target = np.sqrt(q * (1.0 - q) / raw.size) / norm.pdf(norm.ppf(q))
        assert 0.6 < a["mcse"] / target < 1.4
        # Exact repeated draws triple the nominal length but convey no new information.
        assert 0.95 < a["ess"] / b["ess"] < 1.05
        assert 0.9 < a["mcse"] / b["mcse"] < 1.1


def test_pooled_error_and_sign():
    def stats(x):
        return {
            "parameters": {k: [dict(estimate=x, mcse=x, q=q) for q in LEVELS] for k in NAMES[:6]}
        }

    records = contrast(stats(3), stats(4))
    for item in records.values():
        assert len(item) == len(LEVELS)
        for value in item:
            assert value["mcse_units"] == -0.2
            assert value["pooled_mcse"] == 5


def test_inadequate_inputs():
    with pytest.raises(ValueError):
        run(Path("x"), Path("x"), None)
    for x in [np.ones((32, 4)), np.ones((16, 1)), np.ones((13, 4)), np.full((32, 4), np.nan)]:
        with pytest.raises(ValueError):
            quantile_errors(x)
