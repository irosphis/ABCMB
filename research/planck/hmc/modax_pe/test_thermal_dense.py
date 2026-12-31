"""Verify step ownership, event padding and differentiation of parallel HyRex outputs."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hyrex import helium, hydrogen

from . import thermal_dense as dense
from .thermal_lu import method


@pytest.mark.parametrize("count", [2, 31, 1024, 8192])
def test_first_accepted_interval_including_ties(count):
    requested = np.linspace(-8.32, -8.32 + (count - 1) * 5.0e-4, count)
    rng = np.random.default_rng(239)
    t = requested[::5]
    ends = np.sort(
        np.r_[
            t,
            np.nextafter(t, -np.inf),
            np.nextafter(t, np.inf),
            rng.uniform(requested[0] - 0.3, requested[-1] + 0.7, 115),
            np.inf,
            np.inf,
        ]
    )
    owner = jax.jit(dense.ownership)(jnp.asarray(requested), jnp.asarray(ends))
    np.testing.assert_array_equal(owner, np.searchsorted(ends, requested, side="left"))


def integrate(rate, vector, batch, factory=method):
    t0 = rate / 10 - 1
    outputs = jnp.linspace(t0 + 0.002, t0 + 1.28, 640)
    solve = dense.solve if batch else dfx.diffeqsolve
    init = jnp.array([1.0, 2.0]) if vector else jnp.array(1.0)
    result = solve(
        dfx.ODETerm(lambda t, y, p: -p * y * (1 + t * t)),
        factory(),
        t0=t0,
        t1=jnp.inf,
        dt0=0.01,
        y0=init,
        args=rate,
        stepsize_controller=dfx.PIDController(rtol=1.0e-6, atol=1.0e-9),
        event=dfx.Event(lambda t, y, args, **kw: t > -0.36 + args * 0.12),
        saveat=dfx.SaveAt(ts=outputs),
        adjoint=dfx.ForwardMode(),
        max_steps=128,
    )
    return result.ts, result.ys


@pytest.mark.parametrize("vector", [False, True])
def test_same_terminal_event_and_moving_grid(vector):
    def run(parallel):
        def f(a):
            return integrate(a, vector, parallel)

        x = jnp.array([0.65, 1.4])
        return jax.jit(lambda z: jax.jvp(jax.vmap(f), (z,), (jnp.ones_like(z),)))(x)

    native, candidate = run(False), run(True)
    ts = native[0][0]
    live = np.isfinite(ts)
    assert live.any() and (~live).any() and (live[0] != live[1]).any()
    for raw, new in zip(jax.tree.leaves(native), jax.tree.leaves(candidate), strict=True):
        np.testing.assert_array_equal(np.isinf(raw), np.isinf(new))
        np.testing.assert_allclose(raw[live], new[live], rtol=2.0e-12, atol=1.0e-13)


def test_local_method_binding():
    for child, parent, fn in [
        (dense._He, helium.helium_model, "solve_HeII_full"),
        (dense._H, hydrogen.hydrogen_model, "solve_emla"),
        (dense._H, hydrogen.hydrogen_model, "solve_emla_twophoton"),
        (dense._H, hydrogen.hydrogen_model, "solve_TLA"),
    ]:
        original = getattr(parent, fn)
        changed = next(
            m.__dict__[fn]
            for m in child.__mro__
            if fn in m.__dict__ and m.__dict__[fn].__globals__.get("diffeqsolve") is dense.solve
        )
        assert original.__code__ is changed.__code__
        assert original.__defaults__ == changed.__defaults__
        assert original.__globals__["diffeqsolve"] is dfx.diffeqsolve
    with pytest.raises(ValueError, match="binding"):
        dense.bind(lambda x: x)
    with pytest.raises(ValueError, match="schedule"):
        dense.solve(None, dfx.Tsit5(), saveat=dfx.SaveAt(t1=True))
