"""Exercise zero-lane elimination and its fallback under outer JIT."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import quiet


@dataclass(frozen=True)
class Controls:
    error_weights: np.ndarray


def problem():
    n = 8
    k = 6
    t = np.linspace(-10, 0, 101)
    table = np.zeros((n, len(t), 2, 5))
    table[:, :, :, 0] = t[None, :, None]
    table[:, :, :, 1:] = 2
    table[3::4, :70, 1, 1:] = 0
    initial = np.arange(2 * n * k * 3).reshape(k, n, 2, 3).astype(float)
    initial[:, :, 0] = np.repeat(initial[:, ::4, 0], 4, axis=1)
    initial[:4, 3::4, 1] = 0
    y = initial.reshape(n * k, -1)
    p = y * 1.5
    times = np.tile([-8.0, -6.0, -4.0], (n * k, 1))
    times[-n * 2 :, -1] = 0
    return tuple(jnp.asarray(a) for a in (y, times, p, table, jnp.tile(jnp.arange(n), k)))


def solve(y, t, p, ids, control):
    # The counter records how many rows reached this kernel.
    a = y + p
    weights = jnp.asarray(control.error_weights)
    assert len(a) == len(weights)
    saved = jnp.broadcast_to(a[:, None, :].reshape(len(a), 1, 2, 3), (len(a), 3, 2, 3))
    steps = jnp.full_like(ids, len(a))
    return a[:, None, :], saved, dict(calls=steps)


def exercise(*x):
    settings = Controls(np.ones((48, 3)))
    return quiet.evaluate(solve, *x, settings, 4)


def test_prune():
    y, t, p, table, rows = problem()
    a, b, c = jax.jit(exercise)(y, t, p, table, rows)
    np.testing.assert_array_equal(a[:, 0], y + p)
    np.testing.assert_array_equal(b[:, 1].reshape(len(y), -1), y + p)
    np.testing.assert_array_equal(c["calls"], 40)


@pytest.mark.parametrize(
    "reason", ["incoming", "source", "coefficient", "slope", "boundary", "nonfinite"]
)
def test_fallback(reason):
    y, t, p, table, rows = problem()
    if reason == "incoming":
        y = y.at[3, -1].set(1e-20)
    elif reason == "source":
        p = p.at[7, 3].set(0.125)
    elif reason == "coefficient":
        table = table.at[3, 27, 1, 1].set(0.25)
    elif reason == "slope":
        table = table.at[7, 61, 1, -1].set(1e-6)
    elif reason == "boundary":
        t = t.at[7, -1].set(-2.99)
    else:
        table = table.at[7, 3, 1, 2].set(jnp.nan)
    a, b, c = jax.jit(exercise)(y, t, p, table, rows)
    np.testing.assert_array_equal(a[:, 0], y + p)
    np.testing.assert_array_equal(c["calls"], 48)


def test_reject_invalid_shapes():
    with pytest.raises(ValueError):
        quiet.layout(10, 7, 3)
    with pytest.raises(ValueError):
        quiet.layout(10, 4, 11)


def test_actual_elision_counter():
    y, t, p, table, rows = problem()
    tally = jnp.arange(36).reshape(2, 6, 3)
    for variation in [0.0, 1.0]:
        mark = jax.jit(exercise)(y.at[3, -1].set(variation), t, p, table, rows)[2]["elided"]
        history = quiet.audit(tally, mark, 4)
        assert history.shape == (2, 6, 4)
        np.testing.assert_array_equal(history[:, :, :3], tally)
        np.testing.assert_array_equal(
            history[:, :, 3],
            np.where(np.arange(6) < 4, tally[:, :, 2], 0) if not variation else np.zeros((2, 6)),
        )
