"""Synchronized physical rows to full Planck scores, without history serialization."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import modax
import numpy as np
from endpoint import Endpoint
from endpoint import timed as stage_time
from projection.options import Projection
from projection.radial import projector
from research.planck.hmc.operator.device.options import Evolution
from score import make_force, pullback
from target import build_target

from .clock_pipeline import stages
from .live import ModaxEndpoint
from .measure import begin, digest, inputs, measured, save, snapshot, timed
from .step_limit import describe


def upstream_evolution(pe, source, chunk, method, z, report):
    """Use the same pinned evolution_one_k and saved fields as the stage benchmark."""
    from abcmb.utils.batching import jvp_stage
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces

    from .diffrax_control import native_stage, prepare_native

    original = prepare_native(source, pe, method, z, report)
    run = native_stage(original, chunk)
    _, decode = interfaces(pe, Grid())

    @jax.jit
    def times(z, dz):
        t, dt = jvp_stage(jax.vmap(original.lna_grid), z, dz)
        return t[None] if dt is None else jnp.concatenate((t[None], dt))

    def evolve(z, dz):
        h = run(z, dz)
        return decode(h, times(z, dz), z, dz)

    return evolve


def upstream_compute(solver, source, chunk, method, z, report):
    evolve = upstream_evolution(solver.model.PE, source, chunk, method, z, report)
    projections = {}

    def compute(x, diff):
        if diff not in projections:
            projections[diff] = projector(solver.model.SS, diff)
        (z, dz, dp), bg = stage_time(solver.background, x, diff)
        (pt, dpt), evolution = stage_time(evolve, z, dz)
        (c, jac), project = stage_time(
            projections[diff], solver.table, z, dz, dp, pt, dpt, solver.angular
        )
        # evolution_one_k does not export the step controller's counters.
        return c, jac, None, np.array([bg, evolution, project])

    return compute


def caches():
    """Record sizes of the two designated disk caches, excluding model data."""
    result = {}
    for key in ("NUMBA_CACHE_DIR", "JAX_COMPILATION_CACHE_DIR"):
        if path := os.getenv(key):
            files = [p.stat().st_size for p in Path(path).rglob("*") if p.is_file()]
            result[key] = dict(files=len(files), bytes=sum(files))
    return result


def benchmark(args):
    """Keep the original host/device boundaries for both implementations."""
    modax.set_precision("double")
    report = begin(
        args.out, args.name, ["modax-solvers", "numba-enzyme-cuda", "diffrax", "equinox"]
    )
    report["cache_start"] = caches()
    rows = jax.device_put(next(inputs())[1])
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    order, _, scale, score, _ = build_target(args.data, spec)
    report.update(
        parameters=order,
        scales=scale.tolist(),
        components=["Plik", "Commander", "SimAll", "prior"],
        backend=args.backend,
    )
    force = make_force(score)
    if args.backend in ("upstream", "diffrax"):
        from .diffrax_control import UPSTREAM

        solver, duration = measured(Endpoint, rows[:, :6])
        method = "fixediter_kvaerno5" if args.backend == "upstream" else "kvaerno5"
        options = dict(source=UPSTREAM, chunk=args.chunk, method=method)
    elif args.backend == "cuda":
        opt = Evolution("rodas5p", align_events=True, descending=True, register_factors=True)
        solver, duration = measured(Endpoint, rows[:, :6], 512, opt)
        options = asdict(opt)
    else:
        report["kernel"] = describe()
        if report["kernel"]["max_step"] != 0.03:
            raise ValueError("Use the matched step ceiling for the physical comparison")

        def make(seed):
            return ModaxEndpoint(
                seed,
                512,
                "compact",
                Projection(),
                max_directions_per_thread=args.width,
                drop_frozen=args.drop_frozen,
            )

        solver, duration = measured(make, rows[:, :6])
        options = asdict(solver.options)
    report.update(setup_s=duration, options=options, projection=solver.projection.options())
    waves = np.asarray(solver.model.PE.k_axis_perturbations)
    if waves.shape != (200,):
        raise ValueError("Expected the common 200-mode grid")
    report["wave_sha256"] = digest(waves)
    snapshot(args.out, report)
    # Prepare the same background batch in all four processes. The pinned fixed
    # iteration solver requires a sparsity probe before tracing evolution_one_k.
    (z, _, _), report["prepare_background_s"] = measured(solver.background, rows[:, :6], False)
    if args.backend in ("upstream", "diffrax"):
        compute = upstream_compute(solver, args.upstream, args.chunk, method, z, report)
    else:
        compute = solver.compute
    del z
    snapshot(args.out, report)
    baseline = solver.background
    shared = stages(solver.model, solver.gpu)
    steps = {}

    def from_clock(input_rows, dual):
        values, steps[dual] = shared(input_rows, dual)
        return values

    producers = [("native", baseline)]
    if not args.native_only:
        producers.append(("shared", from_clock))

    for key, producer in producers:
        solver.background = producer
        for dual in (False, True):
            label = "dual" if dual else "value"

            def endpoint(x):
                c, jac, counters, budget = compute(x[:, :6], diff=dual)
                if dual:
                    parts, gx, gc = force(x, c)
                    grad = pullback(gx, gc, jac)
                else:
                    parts = score(x, c)
                    grad = gx = gc = None
                return c, jac, parts, grad, gx, gc, counters, budget

            result, cost = timed(endpoint, (rows,), args.warm)
            c, jac, parts, grad, gx, gc, counters, budget = result
            values = dict(c=c, parts=parts, rows=rows)
            if dual:
                values.update(jac=jac, grad=grad, gx=gx, gc=gc)
            for name, a in values.items():
                if a.devices() != {solver.gpu} or not bool(jnp.all(jnp.isfinite(a))):
                    raise ArithmeticError(f"Invalid score or device in {key} {label} {name}")
            entry = f"{key}_{label}"
            data = report["calls"][entry] = dict(
                total=cost, last_stages_s=budget.tolist(), parts=np.asarray(parts).tolist()
            )
            if counters is not None:
                data.update(
                    attempts=int(counters[0]),
                    rejected=int(counters[1]),
                    max_trials=int(counters[2]),
                )
            if key == "shared":
                trials = np.asarray(steps[dual])
                if trials.shape != (2,) or (trials <= 0).any() or (trials >= 4096).any():
                    raise ArithmeticError("Expected one successful time integration per cosmology")
                data["clock_steps"] = trials.tolist()
            save(args.out, entry, **values)
            snapshot(args.out, report)
            print(
                "Direct",
                args.backend,
                entry,
                cost["median_s"],
                np.sum(data["parts"], axis=1),
                data.get("clock_steps"),
                flush=True,
            )
            del values, result, parts, c, grad, gx, gc, jac
    report["end"] = time.time()
    report["cache_end"] = caches()
    snapshot(args.out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--backend", choices=["cuda", "modax", "upstream", "diffrax"], required=True
    )
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--width", type=int, choices=[1, 2, 4])
    parser.add_argument("--drop-frozen", action="store_true")
    parser.add_argument("--warm", type=int, default=3)
    settings = parser.parse_args()
    if settings.backend in ("upstream", "diffrax") and not settings.upstream:
        parser.error("Pass the pinned upstream source directory")
    if settings.backend != "modax" and (settings.width or settings.drop_frozen):
        parser.error("Only modax has a direction limit or a reduced hierarchy")
    benchmark(settings)
