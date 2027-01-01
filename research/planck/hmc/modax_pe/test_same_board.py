"""Tests for cost accounting and the telemetry used by the two-program comparison."""

import numpy as np
import pytest

from .same_board import monitor, timing


def test_disjoint_or_overlapping_samples():
    x = np.array([[t, 4 + t, 60, 1000 + 10 * t, 5000] for t in range(20)])
    r = monitor(x, [(1, 4), (3, 6), (10, 12)])
    assert r["samples"] == 9 and r["peak_MiB"] == 16 and r["median_busy_pct"] == 60
    with pytest.raises(ValueError):
        monitor(x, [(20, 25)])
    with pytest.raises(ValueError):
        monitor(x, [(9, 4)])


def test_separate_history_and_projection_work():
    w = (0.0, 2.0)
    q = dict(all=2.0, passive=1.7, shared=1.5, lanes=1.4)
    comparison = dict(
        seconds=q,
        original_columns_s=0.27,
        windows={k: w for k in q},
        original_window=w,
        shared_window=w,
    )
    a = dict(response_comparison=comparison, columns_s=0.20)
    b = dict(start=4.0, end=5.5, evolution_s=0.88, projection_s=0.11, score_s=0.01)
    trace = np.array([[t, 2500, 70, 1400, 5600] for t in range(7)])
    live, disco = [{}, {}] + [a] * 4, [{}, {}] + [b] * 4
    out = timing(live, disco, trace)
    assert out["disco"]["sum_s"] == 1.0
    assert out["all"]["projection_score_s"] == out["passive"]["projection_score_s"] == 0.27
    assert out["shared"]["projection_score_s"] == out["lanes"]["projection_score_s"] == 0.20
    assert out["shared"]["over_disco"] == 1.7
    with pytest.raises(ValueError):
        timing(live[:-1], disco, trace)
