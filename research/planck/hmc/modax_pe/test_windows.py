"""A manufactured time reader checks the physical ordering and both sides of the fallback."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .windows import counts, overflow, packed, plan


def observation(lo, hi, x):
    return (hi > lo) & (x >= lo) & ((x < hi) | (hi == 0.0))


def test_half_open_convention_and_capacities():
    b = np.array([[-4, -5], [-3, -4], [-2, -4], [-1, 0], [0, 0]])[:, None, :]
    x = np.linspace(-3.0, 0.0, 16)[None, :]
    n = counts(b, x)
    np.testing.assert_array_equal(n.sum(0), [[16, 16]])
    assert n[-1, 0, 0] == 6 and n[-1, 0, 1] == 0 and n[0, 0, 0] == 0
    assert plan(b, x, 2, 4) == ((0, 0), (8, 0), (8, 16), (8, 0))
    with pytest.raises(ValueError):
        plan(b, x, 3)


@pytest.mark.parametrize(
    "cap,fast", [((4, 0), True), ((1, 0), False), ((8,), True), ((3,), False), ((0,), False)]
)
def test_sorted_physical_output_and_fallback(cap, fast):
    n, b, w, t = 3, 2, 4, 8
    lo = jnp.array([[-5.0, -3.0, -10.0, -12.0], [-4.0, -2.0, -8.0, -8.0]])[:, :, None]
    hi = jnp.array([[-2.0, 0.0, -9.0, -8.0], [-3.0, 0.0, -8.0, -7.5]])[:, :, None]
    x = jnp.broadcast_to(jnp.arange(-7.0, 1.0), (b, 1, t))
    on = observation(lo, hi, x)
    # A phase ending at zero owns the last save, including the origin.
    assert bool(overflow(on, cap)) != fast
    initial = jnp.arange(n * b * w).reshape(n, b, w, 1)
    params = initial[0]
    weights = np.arange(w * b).reshape(-1, 1)

    def solver(u, ts, p, wt):
        off = jnp.asarray(wt).reshape(-1, b).T
        h = (
            u[..., None, :]
            + ts[None, ..., None]
            + off[None, ..., None, None]
            + p[None, :, :, None, :]
        )
        return (
            u + ts[None, :, :, -1:] - ts[None, :, :, :1],
            h,
            jnp.stack((off, p[..., 0], off), axis=-1),
        )

    full = solver(initial, jnp.concatenate((lo, jnp.clip(x, lo, hi), hi), -1), params, weights)

    @jax.jit
    def call(u):
        return packed(solver, u, params, weights, lo, hi, x, on, cap)

    end, values, work = call(initial)
    np.testing.assert_array_equal(end, full[0])
    np.testing.assert_array_equal(work, full[2])
    np.testing.assert_array_equal(
        jnp.where(on[None, ..., None], values, 0),
        jnp.where(on[None, ..., None], full[1][..., 1:-1, :], 0),
    )
