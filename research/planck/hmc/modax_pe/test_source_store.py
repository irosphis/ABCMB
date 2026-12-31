"""Test the physical save layout independently of the solver's adaptive trajectory."""

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import evolution, source_store as store, source_moments as moments, step_limit
from .frozen import layout
from .hierarchy import KEEP, N
from .reader import launch_plan


def test_reversible_copy(tmp_path, monkeypatch):
    src = step_limit.source()
    original = src.read_bytes()
    dest = tmp_path / "local"
    store.overlay(dest)
    path = dest / "modax" / "_generated.py"
    with monkeypatch.context() as m:
        m.setattr(step_limit, "source", lambda: path)
        tag = step_limit.describe()
        assert tag["saves"] == "selection" and tag["physical_sources"] and tag["max_step"] == 0.03
        code = path.read_text()
        assert store.transform(store.transform(code, undo=True)) == code
        path.write_text(code.replace("if EMIT_SOURCES:", "if False:", 1))
        with pytest.raises(ValueError):
            step_limit.describe()
    assert src.read_bytes() == original


@pytest.mark.parametrize("phase", ["early", 2, 3])
def test_emission_and_clipping(phase):
    import modax

    if modax.target != "cpu":
        pytest.skip("Executes an isolated generated CPU hook")
    sub = layout(phase, True)
    fields = store.frozen_inputs(sub.active, sub.frozen)
    assert fields[: len(sub.frozen)] == sub.frozen and len(set(fields)) == len(fields)
    assert KEEP == moments.EXPECTED
    rng = np.random.default_rng(794)
    full = rng.normal(size=N)
    active = full[[i for i in KEEP if i in sub.active]]
    p = np.r_[0.198, 3.0, -2.1, np.ones(6), full[list(fields)]]
    obs = rng.normal(size=(2, 3, 34))
    obs[..., 0] = [-6.0, -2.1, 0.0]
    obs[..., 10:12] += 8
    obs[..., 17] += 5
    tab = np.concatenate((np.zeros((2, 13, 17)), obs.reshape(2, -1, 17)), 1)
    emit = store.build(store.slots(sub.active, sub.frozen))
    out = np.full((5, 5), np.nan)
    for idx, t in enumerate((-9.0, -6.0, -2.1, 0.0, 0.0)):
        emit(idx, 5, active, t, p, out.ravel(), tab, 1)
    np.testing.assert_array_equal(out[[0, -1]], 0)
    for j, row in enumerate(obs[1]):
        expected = np.array(moments.scalar(p[0], row[0] > p[2], full[list(KEEP)], row))
        if j == 2:
            expected[:4] = 0.0
        np.testing.assert_allclose(out[1 + j], expected, atol=1.0e-11, rtol=1.0e-14)
    emit(2, 5, active, -5.0, p, out.ravel(), tab, 1)
    np.testing.assert_array_equal(out[2], 0)


def test_incompatible_overlay_fails_before_launch():
    opts = evolution.Options(early_system=True, drop_frozen=True, compact=True)
    with pytest.raises(ValueError, match="overlay"):
        launch_plan(opts, 0, 2, physical_sources=True)


@pytest.mark.parametrize("directions,channels", [(1, 34), (0, 33)])
def test_decline_non_value_shapes(directions, channels):
    args = [
        jnp.zeros((1 + directions, 1, *dims)) for dims in [(32, 64), (1,), (1,), (1, 103), (7,)]
    ]
    opts = evolution.Options(early_system=True, drop_frozen=True, compact=True)
    with pytest.raises(ValueError, match="value grid"):
        jax.eval_shape(
            evolution.solve([0.1], 1, opts), *args, source_weights=jnp.ones((1, 7, channels))
        )


def test_unit_and_layout_guards():
    ss = NS(nonlinear=False, scale_sw=1.0, scale_isw=1.0, scale_dop=2.0)
    pe = NS(_table_layout=lambda: (KEEP, None))
    with pytest.raises(ValueError, match="scale"):
        moments.constants(pe, ss, None, None)
    ss.scale_dop = 1.0
    with pytest.raises(ValueError, match="physical FP64"):
        moments.constants(pe, ss, jnp.ones((1, 1, 4), jnp.float32), None)
    ss.nonlinear = True
    with pytest.raises(ValueError, match="linear lensing"):
        moments.constants(pe, ss, None, None)


def test_compact_consistency_audit():
    from .source_batch import audit

    x = jnp.ones((1, 3, 4, 5, 5)).at[..., -1, :4].set(0.0)
    status = jnp.zeros((3, 4, 4), jnp.int32).at[..., 3].set(5)
    work = jnp.ones((3, 4, 4, 3), jnp.int32)
    full = x, status, work
    valid, scaled, relative, steps = audit(full, full)
    assert valid
    np.testing.assert_array_equal(steps, 12)
    np.testing.assert_array_equal(relative, 0)
    np.testing.assert_array_equal(scaled, 0)
    assert not audit(full, (x, status, work.at[0, 1, 2, 0].add(1)))[0]
    assert not audit(full, (x, status.at[0, 0, 0].set(1), work))[0]
    assert not audit(full, (x.at[0, 1, 2, 3, 4].set(jnp.nan), status, work))[0]
    assert not audit(full, (x.at[..., -1, 0].set(1), status, work))[0]


def test_diagnose_step_count_change_without_hiding_solver_failure():
    from .source_batch import work_delta

    x = jnp.ones((1, 2, 4, 5, 5)).at[..., -1, :4].set(0.0)
    status = jnp.zeros((2, 4, 4), jnp.int32).at[..., 3].set(5)
    work = jnp.ones((2, 4, 4, 3), jnp.int32)
    other = work.at[1, 3, 1:, 1].add(1)
    ref = x, status, work
    y = x.at[0, 1, 3, 0, 4].add(0.5)
    row = work_delta(ref, (y, status, other))
    assert row["complete"] and row["observer_zero"] and row["finite"]
    assert row["changed_modes"] == 1 and row["modes"] == 8
    np.testing.assert_array_equal(row["changed_per_phase"], [0, 1, 1, 1])
    np.testing.assert_array_equal(row["first_changed_per_phase"], [0, 1, 0, 0])
    np.testing.assert_array_equal(row["unchanged_work_l2"], 0)
    assert row["changed_work_l2"][-1] > 0
    for col in (0, 3):
        assert not work_delta(ref, (y, status.at[0, 1, col].add(1), other))["complete"]
    assert not work_delta(ref, (y.at[0, 0, 2, 0, 0].set(jnp.nan), status, other))["finite"]
