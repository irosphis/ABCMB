"""A rejection may retain the old cosmology and still move the foreground."""

import numpy as np
import pytest

from .move_stats import motion


def test_composed_motion_and_pilot_rotation():
    n = 27
    raw = dict(
        accepted=np.array([[True], [False], [True], [True]]),
        fg_accept=np.array([[False], [True], [True], [False]]),
    )
    x = np.zeros((4, 1, n))
    x[:, 0, :] = np.array([1.0, 1.0, 3.0, 5.0])[:, None]
    raw["x"] = x
    raw["endpoint"] = x.copy()
    raw["endpoint"][1] = 999.0
    x[1:, 0, 9] = [2.0, 2.0, 5.0]
    args = (1, 3, list(range(n)), np.zeros((1, n)), np.eye(n)[:, ::-1], np.eye(n) * 2.0)
    s = motion(raw, *args)
    assert s["conditional_after_rejection"] == 1
    c = s["coordinates"][9]
    assert c == pytest.approx(
        dict(hmc=10 / 9, foreground=2 / 9, cross=-2 / 9, total=10 / 9, relative_metric_width=0.5)
    )
    assert s["coordinates"][0]["foreground"] == 0.0
    x[1, 0, 8] += 0.04
    with pytest.raises(AssertionError):
        motion(raw, *args)
