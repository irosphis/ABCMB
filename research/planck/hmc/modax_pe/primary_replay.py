"""Cross primary interpolation, angular summation and ODE precision on a second population."""

from itertools import permutations
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline
from .common_endpoints import FIDUCIAL, reference
from .endpoint_batch import checked_result, prepare_batch
from .evolution import solve
from .measure import digest, measured, save, snapshot
from .phase_precision import PhasePrecision
from .regime_endpoints import counters
from .split_model import endpoint_sky

LAYOUTS = {
    "ddd": ("moving", "quintic"),
    "dss": ("early64",),
    "sss": ("single", "corrected", "offset", "batch"),
}


WARMUP = 12


def schedule(group, systems=LAYOUTS):
    """Balance the evolution order and the within-history projection order."""

    def order(values, i):
        if len(values) == 4:
            # Every ordered adjacent pair occurs once in four groups.
            return [values[(i + j) % 4] for j in (0, 1, 3, 2)]
        choices = tuple(permutations(values))
        return list(choices[i % len(choices)])

    return [(p, order(systems[p], 5 * group + 1)) for p in order(tuple(systems), group)]


def score_map(project, score):
    @jax.jit
    def apply(rows, h, t, bg, inputs):
        c, columns = project(h, t, bg, inputs)
        if columns is not None or c.dtype != jnp.float64:
            raise ValueError("Expected physical FP64 spectra")
        return c, score(rows, c)

    return apply


def layouts(solver, decode, score, chi, measure, n):
    """Keep both interpolation matrices as runtime data. Build one set of shared tables."""
    from projection import common_grid
    from projection.multipoles import basis, matrix, replace

    ss = solver.model.SS
    nodes, ell = basis(ss)
    cubic = matrix(nodes, ell, degree=3, dl=False)
    quintic = matrix(nodes, ell, degree=5, dl=False)
    native, (table, optics, extra), _ = endpoint_sky(solver, decode, "ordered-combined")
    np.testing.assert_array_equal(optics[1].multipoles, cubic)
    changed = replace(optics, quintic)
    shared, (cache, _, low), info = common_grid.build_many(
        ss,
        solver.angular,
        chi,
        measure,
        methods=("combined", "offset", "offset-batch"),
        lens_width=2,
        radials=3,
        single_tables=True,
        context=optics,
    )
    angular = {k: score_map(pipeline.projection(decode, f, n), score) for k, f in shared.items()}
    moving = score_map(native, score)
    raw = (cache, optics, low)
    adjusted = (cache, changed, low)
    native_args = (table, optics, extra)
    quintic_args = (table, changed, extra)
    jax.block_until_ready((raw, adjusted, native_args, quintic_args))
    info.update(cubic_sha256=digest(cubic), quintic_sha256=digest(quintic))
    return (
        {
            "moving": (moving, native_args),
            "quintic": (moving, quintic_args),
            "early64": (angular["combined"], adjusted),
            "single": (angular["combined"], raw),
            "corrected": (angular["combined"], adjusted),
            "offset": (angular["offset"], adjusted),
            "batch": (angular["offset-batch"], adjusted),
        },
        info,
        cache.chi[0],
    )


def channel_layouts(solver, decode, score, chi, measure, n):
    """Compare channel products on one live history, radial table and Wigner operator."""
    from functools import partial

    from projection import common_grid, lens_map
    from projection.multipoles import basis, matrix, replace
    from projection.source_product import PRODUCTS

    ss = solver.model.SS
    quintic = matrix(*basis(ss), degree=5, dl=False)
    optics = replace((solver.angular, lens_map.build(ss, compact=True)), quintic)
    raw, geometry, info = common_grid.build(
        ss,
        solver.angular,
        chi,
        measure,
        method="offset-batch",
        lens_width=2,
        radials=3,
        single_tables=True,
        context=optics,
    )
    project = {}
    for key, product in PRODUCTS.items():
        call = raw if product is None else partial(raw, product=product)
        project[key] = score_map(pipeline.projection(decode, call, n), score), geometry
    jax.block_until_ready(geometry)
    info.update(quintic_sha256=digest(quintic), channel_products=list(PRODUCTS))
    return project, info, geometry[0].chi[0]


def run(
    args, finish, *, products=False, residual=False, compact=False, rays=False, controllers=False
):
    from . import growth_replay, mode_budget

    growth = getattr(args, "growth_replay", False)
    budget = getattr(args, "mode_replay", None)
    log, x, recorded, solver, k, opts, decode, cpu, prep, score, *extra = prepare_batch(
        args,
        refinement=False,
        phase_comparison=True,
        population=True,
        wide_thermal=residual or compact or rays or controllers,
        return_unpack=bool(budget),
        node_design=mode_budget.DESIGN if growth else None,
    )
    n, device = len(x[0]), solver.gpu
    prepared, log["fiducial_s"] = measured(
        lambda: reference(solver, cpu, prep, n, with_clock=rays or controllers)
    )
    chi, measure, *clock = prepared
    start = time.perf_counter()
    if controllers:
        from functools import partial
        from .compact_replay import controller_layouts

        factory = partial(controller_layouts, growth=growth)
    elif rays:
        from .compact_replay import ray_layouts as factory
    elif compact:
        from .compact_replay import layouts as factory
    elif residual:
        from .residual_replay import residual_layouts as factory
    else:
        factory = channel_layouts if products else layouts
    project, info, chi0 = factory(solver, decode, score, chi, measure, n, *clock)
    if budget:
        full = project["nominal"]
        small_k, small_prep, short = mode_budget.build(
            solver, extra[0], score, x[0], full[1], info, budget
        )
        choices = mode_budget.methods(budget)
        project = {name: (full if modes == 200 else short) for name, (_, modes) in choices.items()}
        info["controller_methods"] = list(project)
        mode_budget.check(info)
    log["grid_s"] = time.perf_counter() - start
    if controllers:
        expected_scope = "growth" if growth else None if budget else "probe"
        if log["refinement"].get("ceiling_scope") != expected_scope:
            raise ValueError("Require the matching prefix policy for this replay")
        launch, systems = None, {name: (name,) for name in project}
    elif products or residual or compact or rays:
        launch, systems = None, {"sss": tuple(project)}
    else:
        launch, log["double_build"] = finish(n * len(k))
        systems = LAYOUTS
    readers = {name: PhasePrecision(launch, "sss" if controllers else name) for name in systems}
    if not budget:
        choices = {name: (name if controllers else "nominal", len(k)) for name in systems}
    direct = set()
    if growth:
        choices = {name: (policy, len(k)) for name, (policy, _) in growth_replay.ARMS.items()}
        direct = {name for name, (_, emit) in growth_replay.ARMS.items() if emit}
    engines = {}
    for name, reader in readers.items():
        control, count = choices[name]
        grid = small_k if budget and count == 164 else k
        operator = solve(grid, n, opts, value_ffi=reader, controller=control)
        engines[name] = (
            growth_replay.engine(solver.model, operator) if name in direct else jax.jit(operator)
        )
    log.update(
        common=info,
        fiducial=FIDUCIAL,
        reference_sha256=digest((chi, measure)),
        precision_by_system={name: reader.record() for name, reader in readers.items()},
    )
    save(args.out, "reference", chi=chi, measure=measure, rows=np.asarray(FIDUCIAL))
    snapshot(args.out, log)

    @jax.jit
    def scale(bg, times):
        grid, _ = pipeline.geometry(solver.model.SS, bg[0], times)
        return grid[:, 0] / chi0

    def prepare(i):
        return cpu(x[i, :, :6])

    def consume(i, thermal):
        buffers = jax.device_put(thermal, device)
        (physical, bg), transfer = measured(prep, buffers)
        if budget:
            (reduced, _), second = measured(small_prep, buffers)
            transfer += second
            # Check the time grids before reusing the transfer operator.
            np.testing.assert_array_equal(physical[-1], reduced[-1])
        rows = jax.device_put(x[i], device)
        ratio = np.asarray(scale(bg, physical[-1]))
        if not np.isfinite(ratio).all() or np.max(np.abs(ratio - 1)) > info["schedule"]["margin"]:
            raise ValueError("This physical row needs the moving-grid fallback")
        record = dict(order=schedule(i, systems), transfer_s=transfer, scale=ratio.tolist())
        if args.save_midpoint:
            from .disco_planck import value_point

            z = np.asarray(bg[0][0].z_reion).reshape(-1)
            record["z_reion"] = value_point(x[i], z)[:, 3].tolist()
        for regime, methods in record["order"]:
            count = choices[regime][1]
            state = reduced if budget and count == 164 else physical
            if regime in direct:
                state = (*state, bg[0])
            (h, status, work), ode = measured(engines[regime], *state)
            if growth and h.shape != (
                1,
                n,
                count,
                500,
                info["growth_replay"]["history_fields"][regime],
            ):
                raise ValueError("Unexpected line-of-sight storage")
            if h.dtype != jnp.float64 or status.devices() != {device}:
                raise ValueError("Unexpected state precision or device")
            stats = np.asarray(status)
            calls = counters(stats, np.asarray(work))
            calls["status_sha256"] = digest(stats)
            for method in methods:
                evaluate, geometry = project[method]
                (c, parts), dt = measured(evaluate, rows, h, physical[-1], bg, geometry)
                if c.devices() != {device} or parts.devices() != {device}:
                    raise ValueError("The projected power or likelihood left the device")
                result = dict(c=np.asarray(c), parts=np.asarray(parts), stats=stats)
                delta = checked_result(result, recorded[i], modes=count)
                record[method] = dict(ode_s=ode, project_score_s=dt, component_max=delta, **calls)
                save(args.out, f"{method}_{i:03d}", rows=x[i], recorded=recorded[i], **result)
                del result, c, parts
            del h, status, work
        record["peak_bytes"] = device.memory_stats()["peak_bytes_in_use"]
        log["calls"][str(i)] = record
        log["completed"] = i + 1
        snapshot(args.out, log)
        print(
            "Physical group",
            i + 1,
            len(x),
            [round(record[k0]["project_score_s"], 4) for k0 in project],
            flush=True,
        )
        return None, dict(transfer_s=transfer)

    _, log["queue"] = pipeline.stream(list(range(len(x))), prepare, consume, overlap=True)
    log["end"] = time.time()
    snapshot(args.out, log)
