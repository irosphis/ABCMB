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


def endpoint_sky(solver, decode, variant):
    """Choose one moving FP64 projection once, for every accepted or proposed state."""
    from projection import debye_pair, lens_map
    from projection.options import Projection

    if variant not in ("native", "linear", "paired") or solver.projection != Projection():
        raise ValueError("Require an unmodified full-angle FP64 geometry")
    ss = solver.model.SS
    table = solver.table
    angular = solver.angular
    use_panels = variant != "native"
    if use_panels:
        angular = (angular, lens_map.build(ss))
    radial = None
    if variant == "paired":
        coefficients = jax.device_put(debye_pair.coefficients(table[0]), solver.gpu)
        table = (*table, coefficients)
        radial = "paired64"
    sky = moving(ss, decode, False, factored=use_panels, radial=radial)
    return sky, (table, angular, ()), Projection(radial=radial)


def build(solver, example, args, log, *, projection_force=None):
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
    if projection_force is not None and args.projection != "shared":
        raise ValueError("The optical adjoint requires the shared projection")
    projected = None
    pe, ss = solver.model.PE, solver.model.SS
    # Keep the acceptance path on the original background integrators.
    # Cell quadrature is enabled only in the derivative branch of stages().
    _, (native, _, _) = stages(
        solver.model,
        map_recombination=True,
        late_tau=args.late_tau,
        integral_order=args.force_cells,
    )
    encode, decode = interfaces(pe, Grid())
    k = np.asarray(pe.k_axis_perturbations)
    value_host, log["value_host"] = paired_background(
        native, example, dual=False, workers=args.host_workers
    )
    force_host, log["force_host"] = paired_background(native, example, workers=args.host_workers)
    prep = pipeline.prepare_pairs(lambda tree: tree, encode)

    # A single launch across all modes and cosmologies. Only projection is pairwise.
    accept = make_call(pe, Grid(), 0, warp=True, evolution=solver.evolution)
    full, target_arrays, target_projection = endpoint_sky(solver, decode, args.endpoint_sky)

    def value(y, arrays):
        physical, background = prep(value_host(y))
        h, stats = accept(*physical, pe.k_axis_perturbations)
        return checked(h, stats, full, (physical[-1], background, arrays), solver.samples)[0]

    opts = replace(
        settings("reduced", precision="single"),
        scan_phases=True,
        max_directions_per_thread=None if args.sensitivity_budget else 1,
        early_system=args.early_system,
        time_axis=args.force_time,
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
    if args.emit_sources:
        from . import source_tiles

        if args.projection not in ("linear", "shared"):
            raise ValueError("Select a projection that reads the four coarse fields")
        integrate, decode = source_tiles.build(pe, ss, len(example), opts)
    else:
        integrate = solve(k, len(example), opts)
    if args.projection == "shared":
        chi, measure = pipeline.geometry(ss, background[0], physical[-1])
        schedule = shared_sky.Schedule(radials=args.radial_families)
        tiles, cache = shared_sky.build(ss, chi[0], measure[0], schedule)
        small, low = long_waves.make(ss, cache.chi, schedule)
        ref_arrays = cache, (angle, lens_map.build(ss)), small
        fixed = shared_sky.projector(ss, tiles, schedule, native=low)
        optics = pipeline.projection(decode, fixed, args.width)
        if projection_force is not None:
            from projection import adjoint_sky

            one_bar = adjoint_sky.build(ss, tiles, schedule, low, projection_force)
            projected = pipeline.projection(decode, one_bar, args.width)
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

    def joint(y, arrays, *, contract=False):
        # The pilot needs spectral columns for the metric. The orbit only
        # needs their contraction with one score cotangent per cosmology.
        if (contract and (projected is None or y.shape[-1] != 27)) or (
            not contract and y.shape[-1] != 6
        ):
            raise ValueError("Supply six physical inputs for a pilot or 27 for a projected force")
        physical, background = prep(force_host(y[:, :6]))
        context = background[:2] if args.emit_sources else ()
        h, stats, _ = integrate(*physical, *context)
        if contract:
            c, terms, grad = projected(h, physical[-1], background, arrays, y)
            valid = jnp.all((stats[..., 0] == 0) & (stats[..., 3] == solver.samples), axis=-1)
            for item in (c, terms, grad):
                valid &= jnp.all(jnp.isfinite(item).reshape(len(y), -1), axis=1)
            return (
                jnp.where(valid[:, None, None], c, jnp.nan),
                jnp.where(valid[:, None], terms, jnp.nan),
                jnp.where(valid[:, None], grad, jnp.nan),
            )
        return checked(h, stats, optics, (physical[-1], background, arrays), solver.samples)

    log.update(
        force_options=asdict(opts),
        adjoint_sky=projected is not None,
        delayed_tau=args.late_tau,
        force_cell_order=args.force_cells,
        host_workers=args.host_workers,
        force_projection=mixed.options(),
        force_output_fields=5 if args.emit_sources else 25,
        optics=args.projection,
        target_options=solver.evolution.options(),
        endpoint_sky=args.endpoint_sky,
        projection=target_projection.options(),
    )
    return joint, value, jax.block_until_ready((ref_arrays, target_arrays))
