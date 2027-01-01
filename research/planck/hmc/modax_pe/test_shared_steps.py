"""The four Cartesian sensitivity rows must follow one primal trajectory."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import groups, growth_guard, shared_steps, step_limit
from .test_passive import fixture


def test_reversible_overlay(tmp_path, monkeypatch):
    dest = tmp_path / "joint"
    shared_steps.overlay(dest)
    source = dest / "modax" / "_generated.py"
    text = source.read_text()
    monkeypatch.setattr(step_limit, "source", lambda: source)
    check = step_limit.describe()
    assert check["shared_steps"] == growth_guard.settings()
    assert check["stage_storage"] == check["ordering"] == check["ceiling_scope"] == "probe"
    assert "physical_sources" not in check
    assert shared_steps.transform(shared_steps.transform(text, undo=True)) == text
    source.write_text(text.replace("math.exp(-t)", "math.exp(t)"))
    with pytest.raises(ValueError):
        step_limit.describe()


@pytest.mark.parametrize("phase", ["early", 2, 3])
@pytest.mark.parametrize("corrupt", [None, "counts", "state", "history"])
def test_each_active_copy_matches_the_leader(phase, corrupt):
    tab, y, c, t = fixture()

    def solve(table, state, times, p, w, **kwargs):
        assert bool(kwargs.get("shared_steps")) == (phase == "early")
        # A live row sees either the first physical save or the original start.
        index = 2 if phase == "early" else 0
        valid = jnp.all(times[..., 1] == times[..., index])
        duration = times[..., -1] - times[..., 0]
        x = state.at[0].add(duration[..., None])
        x = jnp.where(valid, x, jnp.nan)
        values = jnp.broadcast_to(x[..., None, :], (*x.shape[:-1], times.shape[-1], 7))
        steps = jnp.broadcast_to((duration > 0)[..., None].astype(jnp.int32), (*duration.shape, 3))
        if corrupt == "state":
            x = x.at[0, 0, 0, 1].add(1.0)
        if corrupt == "history":
            values = values.at[0, 0, 0, -1, 1].add(1.0)
        if corrupt == "counts":
            steps = steps.at[0, 0, 1].add(1)
        return x, values, steps

    run = partial(
        groups.grouped,
        solve,
        limit=1,
        constants=c,
        window_control=True,
        passive_tau=True,
        shared_steps=True,
        phase=phase,
    )
    x, h, work = jax.jit(run)(tab, y, t, jnp.zeros((2, 4, 3)), np.ones((2, 7)))
    assert (h.shape[0], h.shape[-2], work.shape[-1]) == (5, t.shape[-1], 7)
    if corrupt is not None:
        assert jnp.isnan(x[:, 0, 0]).all()
    else:
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(work[..., :3], work[..., 3:6])


def test_three_way_accounting():
    from .shared_force import work_sums, ORDERS

    assert len(set(ORDERS)) == 6
    w = np.ones((2, 4, 4, 7), dtype=np.int32)
    w[..., 6] = 0
    w[0, :, 1, 6] = 1
    assert work_sums(w)["total"] == [32, 28, 32, 32]
    w[0, 0, 0, 6] = 5
    with pytest.raises(ArithmeticError):
        work_sums(w)
