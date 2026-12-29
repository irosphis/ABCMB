"""Quadrature orientation, time derivatives and pre-recombination boundary."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("abcmb")


@pytest.mark.parametrize("reverse", [False, True])
def test_cell_prefix_with_physical_direction(reverse):
    from .cell_integrals import prefix

    with jax.enable_x64():
        x = jnp.array([-10.0, -9.9999, -5.2, -0.8, 0.0])

        def integral(p):
            return prefix(lambda t: p * t**6 + 0.5, x, 4, reverse=reverse)

        value, dot = jax.jit(lambda p: jax.jvp(integral, (p,), (2.0,)))(1.5)
        f = lambda t: 1.5 * t**7 / 7.0 + t / 2.0
        g = lambda t: 2.0 * t**7 / 7.0
        for actual, fun in ((value, f), (dot, g)):
            expected = fun(x[-1]) - fun(x) if reverse else fun(x) - fun(x[0])
            np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=1.0e-13)
            assert float(actual[-1 if reverse else 0]) == 0.0


def test_opacity_curve_partial_first_cell_and_derivative():
    from .cell_integrals import Depth

    with jax.enable_x64():
        x = jnp.array([-10.0, -9.75, -6.5, -3.25, 0.0])
        curve = Depth(x, -(x**3), -3 * x**2)
        q = jnp.concatenate([x, (x[1:] + x[:-1]) / 2])
        y, dy = jax.jvp(jax.vmap(curve.evaluate), (q,), (jnp.ones_like(q),))
        np.testing.assert_allclose(y, -(q**3), rtol=1.0e-14, atol=1.0e-14)
        np.testing.assert_allclose(dy, -3 * q**2, rtol=1.0e-14, atol=1.0e-14)
        assert jnp.isnan(curve.evaluate(jnp.array(-11.0)))


def test_clock_uses_analytic_branch_and_the_original_expansion(monkeypatch):
    from types import SimpleNamespace
    from .cell_integrals import Expansion
    from abcmb.utils import constants as c

    with jax.enable_x64():
        m = SimpleNamespace(
            RecModel=SimpleNamespace(lna_axis_full=jnp.linspace(-9.0, 0.0, 10)),
            species_list=(),
            adjoint=None,
        )

        def unit(self, t, p):
            return jnp.exp(-t) / p["amp"]

        for name in ("aH", "H", "TCMB", "nH"):
            monkeypatch.setattr(Expansion, name, unit)

        def clock(a):
            return Expansion(m, {"amp": a, "omega_r": 1.0}, 4).tau_tab

        y, dy = jax.jvp(clock, (1.2,), (1.0,))
        x = Expansion.lna_tau_tab
        early = jnp.exp(jnp.minimum(x, -16.1)) * c.c_Mpc_over_s / c.H0_over_h
        late = jnp.maximum(0.0, jnp.exp(x) - jnp.exp(-16.1))
        np.testing.assert_allclose(y, early + 1.2 * late, rtol=5.0e-14, atol=2.0e-15)
        np.testing.assert_allclose(dy, late, rtol=5.0e-14, atol=2.0e-15)


def test_nonphysical_layouts():
    from types import SimpleNamespace
    from .cell_integrals import increments, stages

    with jax.enable_x64():
        with pytest.raises(ValueError, match="orders"):
            increments(lambda t: t, jnp.arange(5, dtype=float), 3)
        with pytest.raises(ValueError, match="double"):
            increments(lambda t: t, jnp.arange(5, dtype=jnp.float32), 4)
        with pytest.raises(ValueError, match="optical-depth"):
            stages(SimpleNamespace(specs={"input_tau_reion": False}), 4)
