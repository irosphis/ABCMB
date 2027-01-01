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


def test_only_complete_matching_live_rotation_audits():
    from .band_hmc_report import verify_balance

    errors = dict(log_ratio=2e-12, forward_momentum=1e-11, reverse_momentum=0, probability=1e-13)
    audit = dict(
        stream_sha256="test", decisions=8192, changed=0, max_abs=errors, fresh=dict(paths=256)
    )
    verify_balance(audit, "test", 8192, 256)
    for override in (
        dict(stream_sha256="other"),
        dict(decisions=8191),
        dict(changed=1),
        dict(max_abs={}),
        dict(max_abs=dict(errors, log_ratio=float("nan"))),
        dict(max_abs=dict(errors, probability=1e-7)),
        dict(fresh=dict(paths=255)),
    ):
        with pytest.raises(ValueError, match="proposal-density"):
            verify_balance(dict(audit, **override), "test", 8192, 256)
