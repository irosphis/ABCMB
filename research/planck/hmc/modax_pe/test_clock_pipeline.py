"""Conformal time at redshift zero must follow ABCMB's endpoint convention."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_clock_endpoint_and_derivative():
    pytest.importorskip("modax")
    pytest.importorskip("abcmb")
    from abcmb.utils.interpolators import fast_interp_hermite

    from .shared_clock import today

    x = jnp.linspace(-33.0, 0.0, 10000)
    y = jnp.stack([jnp.exp(x), jnp.exp(x / 2.0)])
    dy = y * jnp.asarray([[1.0], [0.5]])
    v = jnp.stack([x, -2.0 * x])
    dv = jnp.stack([jnp.ones_like(x), -2.0 * jnp.ones_like(x)])
    actual, tangent = jax.jit(lambda a, b, c, d: jax.jvp(today, (a, b), (c, d)))(y, dy, v, dv)

    def original(z, dz):
        return jnp.stack(
            [fast_interp_hermite(0.0, -33.0, 0.0, t, u) for t, u in zip(z, dz, strict=True)]
        )

    np.testing.assert_allclose(actual, original(y, dy), rtol=2.0e-15)
    np.testing.assert_allclose(tangent, original(v, dv), rtol=2.0e-14, atol=1.0e-17)
    assert np.min(np.abs(np.asarray(actual - y[:, -1]))) > 1.0e-9
    with pytest.raises(ValueError, match="knots"):
        today(y[:, :100], dy[:, :100])


def test_consume_table_before_recombination(monkeypatch):
    """Exercise the actual pre-recombination constructor and its JVP."""
    from types import SimpleNamespace

    pytest.importorskip("abcmb")
    from abcmb.background import BackgroundPreRecomb
    from abcmb.utils.interpolators import fast_interp_hermite

    from .tabulated import supplied

    def unavailable(*args):
        raise RuntimeError("The original adaptive clock must stay outside this graph")

    def unit(self, t, p):
        return p["amplitude"] + 0.0 * t

    monkeypatch.setattr(BackgroundPreRecomb, "_tabulate_conformal_time", unavailable)
    for name in ("H", "aH", "nH", "TCMB"):
        monkeypatch.setattr(BackgroundPreRecomb, name, unit)
    grid = jnp.linspace(-10.0, 0.0, 40)
    model = SimpleNamespace(
        RecModel=SimpleNamespace(lna_axis_full=grid), species_list=(), adjoint=None
    )
    p = jnp.array([2.0, 4.0])
    rates = jnp.array([-0.3, -0.2])
    x = jnp.linspace(-33.0, 0.0, 10000)
    tab = jnp.stack([jnp.exp(x), jnp.exp(x / 2.0)])
    dt = tab * jnp.array([[-1.0], [3.0]])

    def inputs(a, t):
        pre = supplied(model, {"amplitude": a}, t)
        return pre.tau0, pre.dtau_tab, pre.recomb_inputs.H_arr

    base, derivative = jax.jvp(inputs, (p, tab), (rates, dt))
    for (today, slopes, h), values, a, expected in (
        (base, tab, p, 1.0 / p),
        (derivative, dt, rates, -rates / p**2),
    ):
        np.testing.assert_array_equal(slopes, jnp.broadcast_to(expected[:, None], tab.shape))
        np.testing.assert_array_equal(h, jnp.broadcast_to(a[:, None], (2, len(grid))))

        def interp(t, s):
            return fast_interp_hermite(0.0, -33.0, 0.0, t, s)

        np.testing.assert_allclose(today, jax.vmap(interp)(values, slopes), rtol=1.0e-14)
