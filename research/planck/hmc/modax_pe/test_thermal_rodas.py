"""Analytic tests of the FP64 chemistry path, independent of the sky comparison."""

import diffrax as dfx
from hyrex import helium, hydrogen
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import thermal_rodas as tr
from .thermal_dense import solve
from .thermal_values import endpoint_settings, producer


@pytest.mark.parametrize("shape", [(), (1,), (2,)])
def test_nonautonomous_dense_and_parameter_derivative(shape):
    t0 = 0.3
    ts = jnp.linspace(0.31, 1.0, 40)
    y0 = jnp.full(shape, 0.7)

    def ode(t, y, p):
        return -3 * (y - p * jnp.sin(t)) + p * jnp.cos(t)

    def integrate(p):
        return dfx.diffeqsolve(
            dfx.ODETerm(ode),
            tr.ThermalRodas(),
            t0=t0,
            t1=1.0,
            y0=y0,
            dt0=0.001,
            args=p,
            saveat=dfx.SaveAt(ts=ts),
            stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-11),
            adjoint=dfx.ForwardMode(),
        ).ys

    values, deriv = jax.jvp(integrate, (1.0,), (1.0,))
    factor = jnp.exp(-3 * (ts - t0))
    exact = jnp.sin(ts) - jnp.sin(t0) * factor
    for a, b in [(values, 0.7 * factor + exact), (deriv, exact)]:
        np.testing.assert_allclose(
            a.reshape(40, -1).T, jnp.broadcast_to(b, (y0.size, 40)), atol=2e-8, rtol=0.0
        )


def test_coupled_stiff_modes():
    # A similarity transform makes a full two-state system with analytic solution.
    matrix = jnp.array([[1.0, 1.0], [-1.0, 1.0]])
    rates = jnp.array([-1.0, -2500.0])
    jac = (matrix * rates) @ matrix.T / 2
    t = jnp.r_[jnp.linspace(0.0, 0.004, 32), jnp.linspace(0.005, 1.0, 64)]
    out = dfx.diffeqsolve(
        dfx.ODETerm(lambda t, y, p: p @ y),
        tr.ThermalRodas(),
        t0=0.0,
        t1=1.0,
        y0=jnp.array([2.0, 0.0]),
        dt0=0.03,
        args=jac,
        saveat=dfx.SaveAt(ts=t),
        stepsize_controller=dfx.PIDController(rtol=1.0e-8, atol=1.0e-11),
    )
    assert int(out.stats["num_rejected_steps"]) > 0
    np.testing.assert_allclose(out.ys, jnp.exp(t[:, None] * rates) @ matrix.T, atol=2e-8, rtol=0.0)


def test_event_and_padding_on_uniform_knots():
    options = dict(
        t0=-1.0,
        t1=jnp.inf,
        y0=jnp.array(1.0),
        dt0=0.01,
        args=1.7,
        event=dfx.Event(lambda t, y, args, **kw: t > -0.45),
        stepsize_controller=dfx.PIDController(rtol=1.0e-7, atol=1.0e-10),
        saveat=dfx.SaveAt(ts=jnp.linspace(-0.999, 1.0, 1024)),
        max_steps=128,
    )
    term = dfx.ODETerm(lambda t, y, p: -p * y * (1 + t * t))
    embedded = solve(term, dfx.Kvaerno3(), replacement=tr.ThermalRodas(), **options)
    direct = dfx.diffeqsolve(term, tr.ThermalRodas(), **options)
    live = np.isfinite(direct.ts)
    assert live.any() and (~live).any()
    np.testing.assert_array_equal(embedded.ts, direct.ts)
    np.testing.assert_allclose(embedded.ys, direct.ys, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("init", [jnp.ones(3), jnp.ones(1, jnp.float32)])
def test_reject_unsupported_state(init):
    with pytest.raises(ValueError, match="FP64"):
        tr.ThermalRodas().step(None, 0.0, 1.0, init, None, None, False)


def test_only_the_local_chemical_phases_change():
    for child, parent, name in [
        (tr._He, helium.helium_model, "solve_HeII_full"),
        (tr._H, hydrogen.hydrogen_model, "solve_emla"),
        (tr._H, hydrogen.hydrogen_model, "solve_emla_twophoton"),
        (tr._H, hydrogen.hydrogen_model, "solve_TLA"),
    ]:
        original, local = getattr(parent, name), getattr(child, name)
        assert original.__code__ is local.__code__
        assert original.__defaults__ == local.__defaults__
        assert original.__globals__["diffeqsolve"] is dfx.diffeqsolve
        assert local.__globals__["diffeqsolve"] is tr._rodas


def test_endpoint_thermal_record():
    settings = dict(opacity=True, thermal_lu=True, batch_width=8)
    assert endpoint_settings(**settings)["output"] == "parallel-hermite"
    changed = endpoint_settings(**settings, thermal_rodas=True)
    assert "chord" not in changed and changed["integrator"] == "rodas5p"
    assert changed["rows_per_worker"] == 8
    with pytest.raises(ValueError, match="batch width"):
        endpoint_settings(opacity=True, thermal_lu=True, thermal_rodas=True)
    with pytest.raises(ValueError, match="parallel FP64"):
        producer(None, "opacity", thermal_rodas=True)


def test_worker_record_and_distinct_caption():
    from .stream_analysis import CAPTION, thermal_contract

    spec = endpoint_settings(opacity=True, thermal_lu=True, batch_width=8, thermal_rodas=True)
    grid = dict(endpoint_thermal=spec, evolution_profile={"name": "combined164"})
    run = dict(
        endpoint_thermal=spec,
        common_grid=grid,
        external_ode=True,
        pilot_bank={"loaded": True},
        value_group_size=16,
        host_workers=2,
    )
    assert thermal_contract(run) == spec
    assert any(
        key.endswith("-combined164-rodas") and "Rodas5P chemistry" in title
        for key, title in CAPTION.items()
    )
    with pytest.raises(ValueError):
        thermal_contract(dict(run, host_workers=4))
    with pytest.raises(ValueError):
        thermal_contract(
            dict(run, common_grid=dict(grid, evolution_profile={"name": "weighted164"}))
        )


def test_active_stencil_ignores_only_early_rsa_values():
    from research.planck.hmc.operator.device.coefficients import FIELDS, PAD, Grid
    from .thermal_rodas_replay import coefficients

    grid = Grid()
    a = np.zeros((2, grid.size, PAD))
    b = a.copy()
    j = FIELDS.index("RSA_TK")
    b[0, 1, j] = 3.0
    b[1, -11, j] = 0.01
    w = np.full((2, 4), -6.0)
    p = ((a, None, w),)
    q = ((b, None, w),)
    errors = {}
    coefficients(errors, p, q)
    assert errors["RSA_TK"]["scaled"] == 3.0
    assert errors["RSA_TK_active"]["scaled"] == 0.01


def test_thermal_timing_order_and_exclusions():
    from .thermal_rodas_replay import order
    from .thermal_sky_report import timing

    pair = dict(
        kvaerno3=dict(host_s=[2.0, 4.0], transfer_s=1.0, ode_s=2.0, project_score_s=1.0),
        rodas5p=dict(host_s=[1.0, 2.0], transfer_s=1.0, ode_s=2.0, project_score_s=1.0),
    )
    assert order(0) == (0, 1, 1, 0) and order(1) == (1, 0, 0, 1)
    calls = dict(completed=3, calls={"0": {}, "1": pair, "2": pair})
    result = timing(calls, skip=1)
    assert result["host"]["ratio"]["median"] == 2.0
    assert result["serial"]["mean_s"] == [7.0, 5.5]
    assert result["gpu"]["ratio"]["wins"] == 0
    with pytest.raises(ValueError):
        timing(calls, skip=3)


def test_thermal_internals_may_have_different_valid_lengths():
    from types import SimpleNamespace as NS
    from .thermal_columns import counts

    def tab():
        return NS(arr=np.zeros((2, 6)), lastnum=np.array([4, 3]), padding_size=np.array([1, 2]))

    bg = NS(xe_tab=tab(), lna_xe_tab=tab())
    np.testing.assert_array_equal(counts(bg, "xe"), [5, 4])
    bg.xe_tab.padding_size[0] = 0
    with pytest.raises(ValueError, match="padding"):
        counts(bg, "xe")


def test_hydrogen_only_species_and_record():
    from types import SimpleNamespace as NS
    from .thermal_dense import _He
    from .stream_analysis import CAPTION, thermal_contract

    both = tr.RodasChemistry.species(NS(panels=True))
    hybrid = tr.HydrogenRodas.species(NS(panels=True))
    assert both[0] is not _He and hybrid == (_He, both[1])
    with pytest.raises(ValueError):
        tr.HydrogenRodas.species(NS(panels=False))
    kwargs = dict(opacity=True, thermal_lu=True, batch_width=8)
    a = endpoint_settings(**kwargs, thermal_rodas="hydrogen")
    assert a["integrator"] == "hydrogen-rodas5p"
    assert endpoint_settings(**kwargs, thermal_rodas=True) == endpoint_settings(
        **kwargs, thermal_rodas="all"
    )
    with pytest.raises(ValueError):
        endpoint_settings(**kwargs, thermal_rodas="helium")
    grid = dict(endpoint_thermal=a, evolution_profile={"name": "combined164"})
    run = dict(
        endpoint_thermal=a,
        common_grid=grid,
        external_ode=True,
        pilot_bank=True,
        value_group_size=16,
        host_workers=2,
    )
    assert thermal_contract(run) == a
    assert any(key.endswith("-combined164-hydrogen") for key in CAPTION)


def test_three_way_host_and_device_balance():
    from .thermal_sky import order

    plans = np.asarray([order(i) for i in range(12, 72)])
    assert plans.shape == (60, 6)
    np.testing.assert_array_equal(plans[:, ::-1], plans)
    assert len(np.unique(plans[:, :3], axis=0)) == 6
    for i in range(3):
        np.testing.assert_array_equal((plans == i).sum(axis=0), np.full(6, 20))
