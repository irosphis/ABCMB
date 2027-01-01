"""Controller, history and paired-run checks for the opt-in hydrogen step grid."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import clock_pairs, thermal_clock as clock
from .thermal_clock_trace import describe, inputs
from .thermal_rodas import ThermalRodas
from .thermal_sky import METHODS, CLOCK_METHODS
from .thermal_sky_report import methods_for
from .thermal_values import endpoint_settings


def test_widths_and_origin_derivative():
    with jax.enable_x64():
        x = jnp.geomspace(1e-9, 1.0, 4097)
        step = jax.jit(clock.interval)(x)
        assert step.dtype == jnp.float64
        assert np.all(step > 0)
        assert np.max(np.abs(np.asarray(step / x - 1))) <= 2 ** -9
        np.testing.assert_array_equal(clock.interval(step), step)
        p = jnp.array(0.2)
        _, deriv = jax.jvp(lambda u: u + clock.interval(u * 0.01), (p,), (1.0,))
        np.testing.assert_array_equal(deriv, 1.0)


def test_no_clock_substitution_for_bounded_or_pi_controller():
    for opts in (dict(dtmax=0.1), dict(pcoeff=0.4, icoeff=0.3)):
        with pytest.raises(ValueError, match="default HyRex"):
            clock.controller(dfx.PIDController(1e-6, 1e-9, **opts))


def test_direct_dense_solution_and_jvp():
    with jax.enable_x64():
        times = jnp.linspace(0.005, 0.75, 100)

        def solve(p):
            return dfx.diffeqsolve(
                dfx.ODETerm(lambda t, y, c: -180.0 * (y - c * jnp.sin(t)) + c * jnp.cos(t)),
                ThermalRodas(),
                t0=0.0,
                t1=0.75,
                dt0=0.1,
                y0=jnp.array(0.7),
                args=p,
                saveat=dfx.SaveAt(ts=times),
                stepsize_controller=clock.controller(dfx.PIDController(1e-9, 1e-12)),
                adjoint=dfx.ForwardMode(),
            ).ys

        y, dy = jax.jvp(solve, (1.0,), (1.0,))
        np.testing.assert_allclose(y, jnp.sin(times) + 0.7 * jnp.exp(-180 * times), atol=1e-7)
        np.testing.assert_allclose(dy, jnp.sin(times), atol=1e-7)


def test_clock_provenance_and_chemistry_modes():
    opts = dict(opacity=True, thermal_lu=True, batch_width=8)
    original = endpoint_settings(**opts, thermal_rodas="hydrogen")
    binary = endpoint_settings(**opts, thermal_rodas="binary")
    assert original["integrator"] == "hydrogen-rodas5p"
    assert "step_fraction_bits" not in original
    assert binary["integrator"] == "binary-hydrogen-rodas5p"
    assert binary["step_fraction_bits"] == clock.FRACTION_BITS
    for methods in (METHODS, CLOCK_METHODS):
        assert methods_for({"methods": dict.fromkeys(reversed(methods))}) == methods
    with pytest.raises(ValueError):
        methods_for({"methods": {"binary": {}}})


def test_archived_pair_and_balanced_neighbours():
    rows, source = inputs()
    assert len(source) == 64
    np.testing.assert_array_equal(rows[:2], rows[2:4])
    np.testing.assert_array_equal(np.nextafter(rows[0, 0], -np.inf), rows[1, 0])
    base = np.random.default_rng(217).normal(size=(16, 27))
    seen = np.zeros((16, 4, 2), int)
    for i in range(72):
        adjacent, cols, signs = clock_pairs.neighbours(i, base)
        np.testing.assert_array_equal(adjacent[:, 4:], base[:, 4:])
        idx = np.arange(16)
        np.testing.assert_array_equal(
            adjacent[idx, cols], np.nextafter(base[idx, cols], signs * np.inf)
        )
        seen[idx, cols, (signs > 0).astype(int)] += 1
    np.testing.assert_array_equal(seen, np.full_like(seen, 9))


def test_different_save_grids_are_never_compared_by_index():
    t = np.tile(np.arange(6.0), (8, 1))
    n = np.full(8, 5)
    y = np.ones((*t.shape, 2))
    t[1::2] += 0.1
    info = describe((t, n, n * 0, t, y, y[:, 0]))
    assert not info["same_times"] and "max_abs_by_field" not in info
    y[3, 3] = 0.5
    with pytest.raises(AssertionError):
        describe((t, n, n * 0, t, y, y[:, 0]))
