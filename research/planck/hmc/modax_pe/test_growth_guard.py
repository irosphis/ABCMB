"""Regression tests for the early step ceiling and observer replay."""

import math
import ast
import numpy as np
import pytest

from . import growth_guard as guard, step_limit


def test_autonomous_scalar():
    assert abs(guard.growth(0.0) - 1.0) < 1e-15
    # Verify the analytic scalar recurrence before using it as a scale estimate.
    for z in (-0.05, 0.05, 0.15):
        assert abs(guard.growth(z) / math.exp(z) - 1) < 2e-10
    assert max(guard.estimate().values()) < 0.25e-4


def test_limits():
    assert guard.upper_bound(-17.0, 1.0e-4, -7.0) == guard.LIMIT
    assert guard.upper_bound(-7.01, 0.1, -7.0) == guard.BASE
    assert guard.upper_bound(-6.0, 1.0e-4, -7.0) == guard.BASE
    assert guard.upper_bound(-8.0, 3.0, -7.0) == guard.BASE
    for x in np.linspace(-18.0, -5.0, 120):
        for k in np.geomspace(1e-6, 5.0, 50):
            h = guard.upper_bound(x, k, -7.0)
            assert guard.BASE <= h <= guard.LIMIT
            if h > guard.BASE:
                assert x + h <= -7.0 + 1e-13
                assert k * math.exp(x) * math.expm1(h) / guard.RADIATION <= 0.256
    with pytest.raises(ValueError):
        guard.upper_bound(-13.0, 0.0, -7.0)


def test_reversible_copy(tmp_path, monkeypatch):
    dest = tmp_path / "copy"
    guard.overlay(dest)
    path = dest / "modax" / "_generated.py"
    monkeypatch.setattr(step_limit, "source", lambda: path)
    record = step_limit.describe()
    assert record["physical_sources"] and record["ceiling_scope"] == "growth"
    assert record["guard"] == guard.settings()
    text = path.read_text()
    assert guard.transform(guard.transform(text, undo=True)) == text
    # The pinned MLIR backend rejects 3-argument min after type inference.
    for node in ast.walk(ast.parse(text)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"min", "max"}
        ):
            assert len(node.args) <= 2
    path.write_text(text.replace("math.exp(-t)", "math.exp(t)"))
    with pytest.raises(ValueError):
        step_limit.describe()


def test_balanced_arms():
    from .growth_replay import ARMS
    from .primary_replay import schedule

    assert set(ARMS.values()) == {(p, d) for p in ("weighted", "guarded") for d in (True, False)}
    systems = {k: (k,) for k in ARMS}
    order = np.array([[a for a, _ in schedule(i, systems)] for i in range(4)])
    for rank in order.T:
        assert set(rank) == set(ARMS)
