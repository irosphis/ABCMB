"""Static grouping and exact dormancy checks for the optical-depth derivative."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import groups, passive
from .evolution import Options


def fixture():
    knots = jnp.arange(11, dtype=jnp.float64)
    tab = jnp.zeros((2, 11, 5, 17))
    tab = tab.at[..., 0].set(knots[None, :, None])
    tab = tab.at[0, 8, 4, 16].set(0.25)
    y = jnp.ones((5, 2, 4, 7)).at[4].set(0.0)
    const = jnp.zeros((5, 2, 6))
    t = jnp.array([[0.1, 1.0, v] for v in (1.1, 5.99, 6.0, 10.0)])
    return tab, y, const, jnp.stack((t, t))


def test_per_mode_guard():
    tab, y, const, times = fixture()
    evaluate = jax.jit(passive.eligible)
    expected = np.array([[True, True, False, False], [True] * 4])
    np.testing.assert_array_equal(evaluate(tab, y, const, times), expected)
    # Any entry, including a stationary component, must flow through the reader.
    y = y.at[0, 0, 2, 1].set(0).at[4, 1, 2, -1].set(1e-80)
    expected[1, 2] = False
    np.testing.assert_array_equal(evaluate(tab, y, const, times), expected)
    invalid = times.at[1, 0, -1].set(jnp.nan).at[1, 1, -1].set(10.1)
    invalid = invalid.at[1, 3, 0].set(-0.1)
    assert not evaluate(tab, y, const, invalid)[1].any()
    assert not evaluate(tab, y, const.at[4, 1, 5].set(0.5), times)[1].any()
    assert not evaluate(tab.at[0, 0, 4, 2].set(1.0), y, const, times)[0].any()
    assert not evaluate(tab.at[0, 4, 0, 0].set(9.0), y, const, times)[0].any()


@pytest.mark.parametrize("separate", [False, True])
def test_permutation(separate):
    p = passive.order(800, separate)
    np.testing.assert_array_equal(np.sort(p), np.arange(800))
    np.testing.assert_array_equal(p[:200], np.arange(0, 800, 4))
    if separate:
        np.testing.assert_array_equal(p[-200:], np.arange(3, 800, 4))
    with pytest.raises(ValueError):
        passive.order(39, separate)


@pytest.mark.parametrize("bad", [None, "idle", "live", "work"])
def test_anchor_and_active_siblings_still_checked(bad):
    tab, y, const, times = fixture()

    def solve(table, state, t, p, w, **options):
        assert options["separate_tau"]
        duration = t[..., -1] - t[..., 0]
        end = state.at[0].add(duration[..., None])
        saved = jnp.broadcast_to(end[..., None, :], (*end.shape[:-1], t.shape[-1], 7))
        work = jnp.broadcast_to((duration > 0)[..., None].astype(jnp.int32), (*duration.shape, 3))
        if bad == "idle":
            saved = saved.at[1, 3, 0, -1, -1].set(2.0)
        if bad == "live":
            end = end.at[0, 3, 3, 0].set(-5.0)
        if bad == "work":
            work = work.at[3, 0, 2].set(1)
        return end, saved, work

    def run(table, state, params, t):
        return groups.grouped(
            solve,
            table,
            state,
            t,
            jnp.zeros((2, 4, 3)),
            np.ones((2, 7)),
            limit=1,
            constants=params,
            window_control=True,
            passive_tau=True,
        )

    end, hist, work = jax.jit(run)(tab, y, const, times)
    assert work.shape == (2, 4, 7)
    np.testing.assert_array_equal(work[..., 6], passive.eligible(tab, y, const, times))
    if bad is None:
        np.testing.assert_allclose(end[0], y[0] + (times[..., -1:] - times[..., :1]))
        np.testing.assert_array_equal(end[1:], y[1:])
        np.testing.assert_array_equal(hist[..., 0, :], end)
    else:
        assert jnp.isnan(end[:, 0, 3 if bad == "live" else 0]).all()


def test_requires_anchored_physical_model():
    with pytest.raises(ValueError, match="anchored"):
        Options(passive_tau=True)


def test_skip_work_is_recorded_once_per_mode():
    from .save_cost import passive_work

    raw = np.full((2, 8, 4, 6), 3, dtype=int)
    control = np.concatenate((raw, np.zeros((2, 8, 4, 1), dtype=int)), axis=-1)
    control[:, :4, 0, 6] = 3
    answer = passive_work(raw, control)
    assert answer["full_attempts"] - answer["reduced_attempts"] == 24
    assert answer["skipped_by_phase"] == [24, 0, 0, 0]
    control[0, 0, 0, 6] = 1
    with pytest.raises(ArithmeticError):
        passive_work(raw, control)
    with pytest.raises(ValueError):
        passive_work(raw, raw)
