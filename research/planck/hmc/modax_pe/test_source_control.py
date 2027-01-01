"""Check the state metric, reduction and adaptive prefix before CUDA replay."""

import numpy as np
import pytest

from . import source_control as ctl, step_limit
from .evolution import Options, solve
from .reader import _specialization
from .primary_replay import schedule


def test_physical_norm_and_order():
    k = np.array([2.0, 0.49, 0.025, 0.003, 1.0e-5])
    fac, weights = ctl.scales(k, 3)
    assert weights.shape == (15, 103)
    np.testing.assert_array_equal(weights[::3], weights[1::3])
    np.testing.assert_array_equal(weights[::3], weights[2::3])
    w = weights[::3]
    np.testing.assert_allclose(w[0, 4:100], 0.01)
    np.testing.assert_array_equal(w[1:, 46:100], 0.0)
    np.testing.assert_array_equal(w[:, 100:], 1.0)
    np.testing.assert_allclose(w[1:, 5], 4.0 / (3 * k[1:]))
    np.testing.assert_allclose(w[1:, 6], 2.0 * np.clip(1.0 / k[1:], 1.0, 1.0e4))
    rng = np.random.default_rng(71)
    y = rng.normal(size=(len(k), 103)) * np.geomspace(1e-12, 1e5, 103)
    e = rng.normal(size=y.shape)
    actual = w * fac[:, None] * e / (1.0e-6 + 1.0e-4 * fac[:, None] * abs(y))
    target = w * e / (ctl.ATOL + ctl.RTOL * abs(y))
    np.testing.assert_allclose(actual, target, rtol=1e-15)
    pi = abs(e[1:, 17] + e[1:, 19]) / 6
    bound = np.linalg.norm((w * e)[1:, [17, 19]], axis=-1)
    assert np.all(pi * np.clip(1.0 / k[1:], 1, 1.0e4) <= bound)
    with pytest.raises(ValueError):
        solve(k[::-1], 3, Options(), controller="weighted")
    with pytest.raises(ValueError):
        ctl.scales([1.0, -1.0], 3)


def test_probe_specializes_only_the_tagged_value(tmp_path, monkeypatch):
    import modax

    ctlpath = tmp_path / "ctrl"
    step_limit.build(ctlpath, 0.03, selected_saves=True, probe_window=True)
    file = ctlpath / "modax" / step_limit.source().name
    monkeypatch.setattr(step_limit, "source", lambda: file)
    record = step_limit.describe()
    assert record["ceiling_scope"] == "probe" and record["saves"] == "selection"
    assert "_abcmb_window" in file.read_text()
    assert modax.target in ("cpu", "cuda")
    for phase in ("early", 2, 3):
        args = (0, False, True, "fp32", True, phase, True)
        system, _ = _specialization(*args)
        alternate, _ = _specialization(*args, window_control=True)
        assert not getattr(system.hook, "_abcmb_window", False)
        assert alternate.hook._abcmb_window
        np.testing.assert_array_equal(system.hook._abcmb_selection, alternate.hook._abcmb_selection)
    assert ctl.policy("nominal") != ctl.policy("weighted")
    with pytest.raises(ValueError):
        ctl.policy("other")


def test_paired_step_schedule():
    systems = {k: (k,) for k in ctl.NAMES}
    order = np.asarray([[key for key, _ in schedule(i, systems)] for i in range(12, 72)])
    for name in systems:
        np.testing.assert_array_equal((order == name).sum(0), 15)
        np.testing.assert_array_equal((order == name).sum(1), 1)
