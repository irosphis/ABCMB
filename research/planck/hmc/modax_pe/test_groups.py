"""Tests for copying primal rows and restoring physical column order."""

import numpy as np
import pytest

from .groups import grouped, sizes


@pytest.mark.parametrize("directions, limit", [(0, 1), (4, None), (4, 1), (4, 2), (5, 2)])
@pytest.mark.parametrize("corrupt", [None, "end", "saved", "steps"])
def test_direction_groups(directions, limit, corrupt):
    import jax.numpy as jnp

    copies, width = sizes(directions, limit)
    if copies == 1 and corrupt:
        pytest.skip("No copy to corrupt")
    batch, modes = 3, 5
    rng = np.random.default_rng(3)
    y = jnp.asarray(rng.normal(size=(directions + 1, batch, modes, 2)))
    u = jnp.asarray(rng.normal(size=(batch, 4, directions + 1, 2)))
    c = jnp.asarray(rng.normal(size=(directions + 1, batch, 2)))
    t = jnp.asarray(rng.normal(size=(batch, modes, 3)))
    p = jnp.asarray(rng.normal(size=(batch, modes, 3)))
    weights = rng.normal(size=(modes * batch, 2))

    def solver(table, state, ts, params, w, *, constants):
        assert state.shape == (1 + width, copies * batch, modes, 2)
        np.testing.assert_array_equal(ts, np.repeat(t, copies, axis=0))
        np.testing.assert_array_equal(params, np.repeat(p, copies, axis=0))
        np.testing.assert_array_equal(w, np.repeat(weights, copies, axis=0))
        a = state + constants[:, :, None, :] + jnp.moveaxis(table[:, 2], 1, 0)[:, :, None, :]
        hist = jnp.broadcast_to(a[..., None, :], (*a.shape[:-1], 3, 2))
        steps = jnp.broadcast_to(ts, (batch * copies, modes, 3))
        if corrupt == "steps":
            steps = steps.at[1, 2, 0].add(1)
        if corrupt == "end":
            a = a.at[0, 1, 2, 0].add(1.0)
        if corrupt == "saved":
            hist = hist.at[0, 1, 2, 0, 1].add(1.0)
        return a, hist, steps

    end, hist, steps = grouped(solver, u, y, t, p, weights, constants=c, limit=limit)
    expected = y + c[:, :, None, :] + jnp.moveaxis(u[:, 2], 1, 0)[:, :, None, :]
    np.testing.assert_array_equal(steps, t)
    np.testing.assert_array_equal(hist[..., 2, :], expected)
    if corrupt:
        expected = expected.at[:, 0, 2].set(jnp.nan)
    np.testing.assert_array_equal(end, expected)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_limit(bad):
    with pytest.raises(ValueError):
        sizes(4, bad)
