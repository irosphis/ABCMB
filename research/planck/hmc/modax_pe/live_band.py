"""Route the measured 164-mode physical Jacobian through the direct Verlet scan."""

import jax
import jax.numpy as jnp
import numpy as np

from . import band_force, pipeline
from .measure import digest


def check(args):
    """Only allow the measured eight-row derivative and optical configuration."""
    if not (
        args.chains == band_force.N
        and args.ode_precision == "single"
        and args.host_workers == 2
        and args.wave_tiles == 1
        and args.early_system
        and args.merge_saves
        and args.atomic_rates
        and args.column_pullback
        and args.endpoint_sky == "native"
        and not args.primary_spline
        and not args.angular_response
    ):
        raise ValueError("Use the band-hmc preset alone for live 164-mode responses")


def checked(c, columns, status, relative_distance, margin):
    """Fail the enclosing checked block on invalid modes or out-of-table distances."""
    if (
        c.shape != (8, 4, 2509)
        or columns.shape != (6, *c.shape)
        or status.shape != (8, 164, 4)
        or relative_distance.shape != (8,)
        or c.dtype != jnp.float64
        or columns.dtype != jnp.float64
    ):
        raise ValueError("Invalid banded response contract")
    valid = (
        (status[..., 0] == 0)
        & (status[..., 1] > status[..., 2])
        & (status[..., 2] >= 0)
        & (status[..., 3] == 500)
    ).all(axis=1)
    valid &= jnp.abs(relative_distance - 1.0) <= margin
    valid &= jnp.isfinite(c).all(axis=(1, 2)) & jnp.isfinite(columns).all(axis=(0, 2, 3))
    valid &= (c[..., :2] == 0).all(axis=(1, 2))
    return (
        jnp.where(valid[:, None, None], c, jnp.nan),
        jnp.where(valid[None, :, None, None], columns, jnp.nan),
    )


def callback(cpu, sample):
    """Use the same CPU buffer shapes as the independently timed physical solve."""
    example = cpu(np.asarray(sample))
    buffers = jax.tree.map(lambda t: jax.ShapeDtypeStruct(t.shape, t.dtype), example)

    def host(y):
        return jax.pure_callback(cpu, buffers, y, vmap_method="sequential")

    return host


def build(rows, opts, out, report):
    log = {}
    solver, cpu, prep, evolve, jacobian, geometry, _ = band_force.build_physics(
        rows, opts, out, log
    )
    host = callback(cpu, rows)
    margin = log["common"]["schedule"]["margin"]
    reference = geometry[0]
    signature = dict(
        controller="weighted_response",
        reference=band_force.FIDUCIAL,
        chi_sha256=digest(reference.chi),
        measure_sha256=digest(reference.measure),
        physical=log["evolution_profile"],
        optics=log["common"],
        derivative="live physical columns",
        late_tau=True,
        integral_order=4,
        saha_panels=True,
    )
    report.update(
        model_s=log["model_s"],
        host=log["background"],
        thermal_setup_s=log["host_setup_s"],
        grid_s=log["grid_s"],
        endpoint_sky="banded-live",
        projection=dict(profile="banded", primary_spline="quintic", lensed=True),
        live_band=signature,
    )

    def joint(y, data):
        physical, bg = prep(host(y))
        history, status, _ = evolve(*physical)
        c, jac = jacobian(history, physical[-1], bg, data)
        distance, _ = pipeline.geometry(solver.model.SS, bg[0], physical[-1])
        return checked(c, jac, status, distance[:, 0] / data[0].chi[0], margin)

    return solver, joint, (geometry,)
