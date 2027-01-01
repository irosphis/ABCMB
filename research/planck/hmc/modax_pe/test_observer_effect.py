"""Seed pairing must not turn shared Monte Carlo noise into a parameter shift."""

import numpy as np
import pytest

from .observer_effect import effect


def test_direct_caption():
    from reference.contours import legend

    prefix = "ABCMB-split-common-grid-table32-sss-quintic-opacity-lu-batched-source32-disco-"
    for profile, cap in (("direct164", "standard cap"), ("combined164", "growth cap")):
        name, note = legend({"source": prefix + profile, "warm_frame": True})
        assert "split HMC" in name and cap in note and "five fields" in note
        for suffix in ("-hydrogen", "-rodas", "-binary"):
            _, label = legend({"source": prefix + profile + suffix})
            assert cap in label and "Rodas5P" in label


def test_paired_chains():
    a = np.random.default_rng(752).normal(size=(288, 32, 3))
    names = ("first", "second", "third")
    b = a.copy()
    b[..., 1] += np.arange(32)
    comparison = effect(a, b, names)
    assert comparison["first"]["paired_se_in_sd"] == 0
    s = comparison["second"]
    assert s["mean_shift"] == pytest.approx(15.5)
    scale = np.std(a[..., 1], ddof=1)
    assert s["paired_se_in_sd"] * scale == pytest.approx(np.std(np.arange(32), ddof=1) / 32**0.5)
    with pytest.raises(ValueError):
        effect(a[:, :-1], b[:, :-1], names)
