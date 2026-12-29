"""Check unrolled increment lifetimes, ordering independence and exact overlay recovery."""

from types import SimpleNamespace

import numpy as np
import pytest

from . import coupling, stage_storage, step_limit


@pytest.mark.parametrize("directed", [True, False])
def test_storage_overlay(tmp_path, monkeypatch, directed):
    with pytest.raises(ValueError, match="unrolled"):
        step_limit.build(tmp_path / "bad", 0.03, stage_storage=True, rolled=True)
    dest = tmp_path / "overlay"
    step_limit.build(dest, 0.03, selected_saves=True, stage_storage=True, directed=directed)
    path = dest / "modax" / "_generated.py"
    compile(path.read_text(), str(path), "exec")
    monkeypatch.setattr(step_limit, "source", lambda: path)
    data = step_limit.describe()
    assert data["stage_storage"] == "increments"
    assert data.get("ordering") == ("directed" if directed else None)
    assert data["saves"] == "selection"
    path.write_text(path.read_text().replace("SLOTS = use_slots", "SLOTS = not use_slots"))
    with pytest.raises(ValueError, match="stage layout"):
        step_limit.describe()


def test_storage_binding():
    from modax import _precision
    from modax._generated import plan_system, resolve_method
    from .reader import _specialization

    for phase, columns, loop in (
        ("early", 1, False),
        ("early", 2, False),
        ("early", 1, True),
        (2, 1, False),
    ):
        system, opts = _specialization(columns, loop, False, "fp64", True, phase, True)
        plan = plan_system(system, (1 + columns) * opts.spec.n_params, opts.spec)
        method = resolve_method(plan, opts)
        ok = phase == "early" and columns == 1 and not loop
        assert stage_storage.eligible(plan, method, _precision.REAL_NP) is ok
        assert not stage_storage.eligible(plan, method, np.int32)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_retry_rebuilds_coefficients_and_never_reuses_a_stage(monkeypatch, dtype):
    from modax._target import cuda

    rng = np.random.default_rng(24)
    n = 30
    target = np.eye(n, dtype=dtype) + rng.normal(size=(n, n)).astype(dtype) / n
    storage = np.full(n, np.nan, dtype=dtype)
    records = []

    def prepare(du, y, t, p, pbuf, hseed, zero):
        records.append(t)
        du[:25] = p[:25]

    def action(row, p, du):
        return row[:n] * du[0] + np.roll(row[:n], 1) * du[24]

    def store(values, work, start):
        work[start : start + n] = values

    def solve(matrix, piv, row):
        row[:n] = np.linalg.solve(matrix, row[:n])

    monkeypatch.setattr(coupling, "response", lambda *a: (prepare, action, store))
    monkeypatch.setattr(cuda, "jit", lambda **k: lambda f: f)
    step = stage_storage.build(SimpleNamespace(n=n), None, solve, dtype)
    increments = np.full((8, 2 * n), np.nan, dtype=dtype)
    for time in (1.0, 1.25):
        p = rng.normal(size=n).astype(dtype)
        for i in range(8):
            before = increments.copy()
            rhs = rng.normal(size=2 * n).astype(dtype)
            increments[i, :n] = rhs[:n]
            work = rhs.copy()
            work[:n] = np.nan
            step(target, None, storage, increments, i, work, None, p, time, None, None, None)
            expected = np.linalg.solve(target, rhs[:n])
            derivative = np.linalg.solve(target, rhs[n:] + action(expected, None, p))
            np.testing.assert_array_equal(increments[i], np.r_[expected, derivative])
            np.testing.assert_array_equal(increments[:i], before[:i])
            np.testing.assert_array_equal(increments[i + 1 :], before[i + 1 :])
            np.testing.assert_array_equal(storage[:25], p[:25])
            assert np.isnan(storage[25:]).all()
    assert records == [1.0, 1.25]


def test_only_tagged_directional_readers_can_use_probe_storage(tmp_path, monkeypatch):
    from .reader import _specialization

    dest = tmp_path / "probe"
    step_limit.build(
        dest, 0.03, probe_window=True, probe_directed=True, stage_storage=True, selected_saves=True
    )
    generated = dest / "modax" / "_generated.py"
    monkeypatch.setattr(step_limit, "source", lambda: generated)
    compile(generated.read_text(), str(generated), "exec")
    cfg = step_limit.describe()
    assert cfg["ceiling_scope"] == cfg["ordering"] == cfg["stage_storage"] == "probe"
    for selected in (True, False):
        s, _ = _specialization(
            1, False, True, "fp32", True, "early", True, storage_control=selected
        )
        assert getattr(s.hook, "_abcmb_storage", False) is selected
