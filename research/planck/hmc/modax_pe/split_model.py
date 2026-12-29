"""Build a mixed direct force and a separate FP64 value-only acceptance path."""

from dataclasses import asdict, replace

import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline
from .stream import paired_background


def checked(history, stats, project, args, samples):
    """Propagate invalid physical trajectories. The driver refuses nonfinite blocks."""
    valid = jnp.all((stats[..., 0] == 0) & (stats[..., 3] == samples), axis=-1)
    c, jac = project(history, *args)
    valid &= jnp.all(jnp.isfinite(c), axis=(1, 2))
    if jac is not None:
        valid &= jnp.all(jnp.isfinite(jac), axis=(0, 2, 3))
        jac = jnp.where(valid[None, :, None, None], jac, jnp.nan)
    return jnp.where(valid[:, None, None], c, jnp.nan), jac


def moving(ss, decode, dual, *, factored=False, radial=None):
    """Keep the moving native grid and the complete FP64 endpoint."""
    from projection import channels, lens_map
    from projection.radial import projector

    kwargs = dict(source=channels.source(ss), lensing=lens_map.from_nodes) if factored else {}
    call = projector(ss, dual, radial, "full", **kwargs)

    def project(table, z, dz, dp, pt, dpt, angular, _):
        return call(table, z, dz, dp, pt, dpt, angular)

    return pipeline.projection(decode, project, 2)


def build(solver, example, args, log):
    """One compiled scan may use modax FP32 and the independent FP64 warp kernel.

    modax precision is process-wide. The warp implementation does not share
    the Numba type policy. All CPU, likelihood and HMC work remains in FP64.
    """
    from boltzmann import stages
    from projection import lens_map, long_waves, shared_sky
    from projection.angular import geometry
    from projection.local import initial_values
    from projection.options import Projection
    from research.planck.hmc.operator.device.binding import make_call
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces

    from .evolution import solve
    from .live import settings

    if solver.projection != Projection() or solver.evolution.pcr_precision != "fp64":
        raise ValueError("Require the full FP64 acceptance calculation")
    pe, ss = solver.model.PE, solver.model.SS
    _, (native, _, _) = stages(solver.model, map_recombination=True, late_tau=args.late_tau)
    encode, decode = interfaces(pe, Grid())
    k = np.asarray(pe.k_axis_perturbations)
    value_host, log["value_host"] = paired_background(native, example, dual=False)
    force_host, log["force_host"] = paired_background(native, example)
    prep = pipeline.prepare_pairs(lambda tree: tree, encode)

    # A single launch across all modes and cosmologies. Only projection is pairwise.
    accept = make_call(pe, Grid(), 0, warp=True, evolution=solver.evolution)
    full = moving(ss, decode, False)
    target_arrays = solver.table, solver.angular, ()

    def value(y, arrays):
        physical, background = prep(value_host(y))
        h, stats = accept(*physical, pe.k_axis_perturbations)
        return checked(h, stats, full, (physical[-1], background, arrays), solver.samples)[0]

    opts = replace(
        settings("reduced", precision="single"),
        scan_phases=True,
        max_directions_per_thread=None if args.sensitivity_budget else 1,
        early_system=args.early_system,
        radiation_time=args.force_time == "radiation",
        quiet_prefix=(120, 120, 55, 0) if args.quiet_tau else (),
        sensitivity_budget=args.sensitivity_budget,
        split_quotients=True,
        wave_tiles=args.wave_tiles,
    )
    mixed = Projection("float32", 0.125, "float32", "full")
    angle = geometry(ss, fraction=mixed.fraction, precision=mixed.angular)
    if args.projection == "shared" or args.groups:
        physical, background = jax.jit(lambda y: prep(value_host(y)))(example)
        if args.groups:
            caps = pipeline.host_plan(physical, k, args.groups, opts.rate)
            opts = replace(opts, save_windows=caps)
    if args.projection == "shared":
        chi, measure = pipeline.geometry(ss, background[0], physical[-1])
        schedule = shared_sky.Schedule()
        tiles, cache = shared_sky.build(ss, chi[0], measure[0], schedule)
        small, low = long_waves.make(ss, cache.chi, schedule)
        ref_arrays = cache, (angle, lens_map.build(ss)), small
        fixed = shared_sky.projector(ss, tiles, schedule, native=low)
        optics = pipeline.projection(decode, fixed, args.width)
        log.update(schedule=asdict(schedule), blocks_radial=tiles, radial_width=args.width)
    else:
        linear = args.projection == "linear"
        optics = moving(ss, decode, True, factored=linear, radial=mixed.radial)
        samples = jax.device_put(initial_values(solver.table[0], mixed.radial), solver.gpu)
        ref_arrays = (
            (*solver.table, samples),
            (angle, lens_map.build(ss)) if linear else angle,
            (),
        )
    integrate = solve(k, len(example), opts)

    def joint(y, arrays):
        physical, background = prep(force_host(y))
        h, stats, _ = integrate(*physical)
        return checked(h, stats, optics, (physical[-1], background, arrays), solver.samples)

    log.update(
        force_options=asdict(opts),
        delayed_tau=args.late_tau,
        force_projection=mixed.options(),
        optics=args.projection,
        target_options=solver.evolution.options(),
        projection=solver.projection.options(),
    )
    return joint, value, jax.block_until_ready((ref_arrays, target_arrays))
