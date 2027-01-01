"""Route the measured 164-mode physical Jacobian through the direct Verlet scan."""

import jax
import jax.numpy as jnp
import numpy as np

from . import band_force, pipeline
from .measure import digest


def check(args):
    """The derivative and optical kernels always see complete groups of eight."""
    if getattr(args, "passive_tau", None) == "measure" and args.chains == band_force.N:
        raise ValueError("Measure passive optical depth on two or four live groups")
    if not (
        args.chains in (band_force.N, 2 * band_force.N, 4 * band_force.N)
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


def callback(cpu, sample, *, ahead=None):
    """Use the same CPU buffer shapes as the independently timed physical solve."""
    example = cpu(np.asarray(sample))
    buffers = jax.tree.map(lambda t: jax.ShapeDtypeStruct(t.shape, t.dtype), example)

    if ahead is not None:
        return ahead.bind(cpu, buffers)

    def host(y):
        return jax.pure_callback(cpu, buffers, y, vmap_method="sequential")

    return host


def grouped(rows, host, device, width, *, prefetch):
    """Use one device history buffer and at most one pending exact CPU group."""
    from .chain_groups import evaluate

    if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) % width:
        raise ValueError("Group complete physical rows")
    groups = len(rows) // width
    if groups not in (1, 2, 4) or prefetch != (groups > 1):
        raise ValueError("Only grouped physical gradients use ordered CPU lookahead")
    return evaluate(rows, host, device, groups, prefetch=prefetch, columns=True)


def chemistry_record(mode):
    """Keep the step policy in the chain identity and resume checks."""
    if mode not in ("binary", "hydrogen"):
        raise ValueError("Use hydrogen or binary for the live thermal clock")
    record = dict(helium="kvaerno3", hydrogen="rodas5p", dense="parallel")
    if mode == "binary":
        from .thermal_clock import FRACTION_BITS

        record["step_fraction_bits"] = FRACTION_BITS
    return record


def response_operator(method, model, info, decode, standard):
    """Return a static projection choice with the six-column physical output contract."""
    if method is None:
        return standard
    if method not in ("packed", "sources"):
        raise ValueError("Unknown live response optics")
    from projection import compact_response

    optical = compact_response.operator(model.SS, info, packed=True)
    if method == "sources":
        from . import source_response

        return source_response.projection(model, optical, band_force.N)
    return pipeline.projection(decode, optical, band_force.N)


def build(
    rows, opts, out, report, *, ahead=None, measure_passive=False, shared=False, chemistry=None,
    response_optics=None,
):
    width = band_force.N
    if (len(rows) > width) != (ahead is not None):
        raise ValueError("The live CPU queue must match the physical group layout")
    sample = rows[:width]
    log = {}
    controller = "shared_response" if shared else "weighted_response"
    solver, cpu, prep, evolve, standard, geometry, decode = band_force.build_physics(
        sample, opts, out, log, controller=controller, chemistry=chemistry
    )
    jacobian = response_operator(response_optics, solver.model, log["common"], decode, standard)
    if measure_passive:
        from .save_cost import compare

        if not opts.passive_tau:
            raise ValueError("The measurement must use the passive configuration")

        def prepare(y):
            buffers = jax.device_put(cpu(np.asarray(y)), solver.gpu)
            return prep(buffers)[0]

        report["passive_comparison"] = compare(
            np.asarray(rows),
            len(rows) // width,
            prepare,
            np.asarray(solver.model.PE.k_axis_perturbations),
            opts,
            passive=True,
            controller=controller,
        )
        print("Passive response ratios", report["passive_comparison"]["paired_speedup"], flush=True)
    host = callback(cpu, sample, ahead=ahead)
    if ahead is not None:
        report.update(
            chain_groups=len(rows) // width, group_size=width, host_counters=ahead.counters
        )
    margin = log["common"]["schedule"]["margin"]
    reference = geometry[0]
    signature = dict(
        controller=controller,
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
    if response_optics is not None:
        signature["response_optics"] = response_optics
    if opts.passive_tau:
        signature["passive_tau"] = True
    if chemistry:
        signature["chemistry"] = chemistry_record(chemistry)
    report.update(
        model_s=log["model_s"],
        host=log["background"],
        thermal_setup_s=log["host_setup_s"],
        grid_s=log["grid_s"],
        endpoint_sky="banded-live",
        projection=dict(profile="banded", primary_spline="quintic", lensed=True),
        live_band=signature,
    )

    def device(buffers, data):
        physical, bg = prep(buffers)
        history, status, _ = evolve(*physical)
        # The reduced source map uses the original RSA cuts for each wave.
        extra = (physical[2],) if response_optics == "sources" else ()
        c, jac = jacobian(history, physical[-1], bg, data, *extra)
        distance, _ = pipeline.geometry(solver.model.SS, bg[0], physical[-1])
        return checked(c, jac, status, distance[:, 0] / data[0].chi[0], margin)

    def joint(y, data):
        return grouped(
            y, host, lambda _, buffers: device(buffers, data), width, prefetch=ahead is not None
        )

    return solver, joint, (geometry,), (host, device)
