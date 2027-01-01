"""Common random numbers and correlated repeats in the live sampler report."""

import numpy as np
import pytest

from .grouped_hmc import effect


def test_effect_keeps_repeated_samples_and_the_chain_index():
    x = np.arange(12.0).reshape(2, 3, 2)
    y = x + np.array([0, 1, 2])[None, :, None]
    names = ["a", "b"]
    expected = effect(x, y, names)
    scale = x[..., 0].std(ddof=1)
    assert expected["a"]["shift_in_sd"] == pytest.approx(1 / scale)
    assert expected["b"]["paired_mcse_in_sd"] == pytest.approx(1 / np.sqrt(3) / scale)
    assert effect(x, x, names)["a"] == dict(shift_in_sd=0, paired_mcse_in_sd=0)


def test_effect_rejects_unusable_samples():
    x = np.arange(12.0).reshape(2, 3, 2)
    for a, b in [(x, x[1:]), (0 * x, x), (x, x * np.nan), (x[:, :1], x[:, :1])]:
        with pytest.raises(ValueError):
            effect(a, b, ["a", "b"])
