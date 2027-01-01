"""One shared thermal history for a wide FP64 endpoint and a tighter perturbation grid."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline
from .evolution import Options, solve
from .measure import begin, digest, measured, save, snapshot
from .split_model import endpoint_sky
from .stream import paired_background
from .value_cost import two_calls


def validate_rows(x, recorded, ids, *, population):
    """Preserve round-major order, then pack complete groups of 16 cosmologies."""
    expected, chains = (np.arange(97, 378, 8), 32) if population else (np.arange(129, 506, 8), 16)
    if (
        x.shape != (len(expected), chains, 27)
        or recorded.shape != (len(expected), chains, 4)
        or any(v.dtype != np.float64 or not np.isfinite(v).all() for v in (x, recorded))
        or not np.array_equal(ids, expected)
    ):
        raise ValueError("Unexpected replay positions, input precision or round IDs")
    return x.reshape(-1, 16, 27), recorded.reshape(-1, 16, 4)


def collect(source, destination, *, population=False):
    """Only send positions and component values to the GPU worker."""
    from reference.compare_resolution import rows
    from reference.samples import NAMES

    m = json.loads((source / "summary.json").read_text())
    ids = m["first"] + m["stride"] * np.arange(m["used_per_chain"])
    x, recorded, _ = rows(source, ids, ("x", "abcmb"))
    validate_rows(x, recorded, ids, population=population)
    if m["names"] != NAMES:
        raise ValueError("Wrong physical parameter order")
    with destination.open("xb") as stream:
        np.savez(
            stream,
            rows=x,
            recorded=recorded,
            ids=ids,
            source=np.frombuffer(bytes.fromhex(m["stream_sha256"]), dtype=np.uint8),
        )


def read(path, *, population=False):
    with np.load(path, allow_pickle=False) as f:
        x, recorded, ids = (f[k] for k in ("rows", "recorded", "ids"))
        src = f["source"]
    x, recorded = validate_rows(x, recorded, ids, population=population)
    if src.shape != (32,) or src.dtype != np.uint8:
        raise ValueError("Missing physical rows, components or source identifier")
    return x, recorded, ids, src.tobytes().hex()


def physical_kernel(k, n, config, launch):
    """Two launches of half the width, or one launch of n saved trajectories per wave."""
    wide = solve(k, n, config, value_ffi=launch)

    def one(*inputs):
        return wide(*inputs)[:2]

    if launch is None:
        return jax.jit(one), None
    pair = two_calls(solve(k, n // 2, config, value_ffi=launch))
    return jax.jit(one), jax.jit(lambda *inputs: pair(*inputs, k))


def compare_width(i, physical, engines):
    """Change only the launch width. Include the on-device join in the half-width cost."""
    modes = ("wide", "two") if i % 2 == 0 else ("two", "wide")
    output, timing = {}, {}
    for key in modes:
        output[key], timing[key] = measured(engines[key], *physical)
    h, status = output["wide"]
    other, counts = output["two"]
    valid = ((status[..., 0] == 0) & (status[..., 3] == 500)).all()
    if not bool(valid & jnp.all(jnp.isfinite(h))):
        raise ArithmeticError("Invalid trajectory")
    if not bool(
        ((counts[..., 0] == 0) & (counts[..., 3] == 500)).all() & jnp.all(jnp.isfinite(other))
    ):
        raise ArithmeticError("Invalid paired trajectories")
    return dict(
        seconds=timing,
        attempts=int(status[..., 1].sum()),
        order=modes,
        changed_counters=int(jnp.sum(jnp.any(status != counts, axis=-1))),
        max_history_error=float(jnp.max(jnp.abs(h - other))),
    )


def checked_result(result, recorded, *, modes=200):
    """Keep failure counters in the returned record even in a one-call evaluation."""
    c, parts, stats = (np.asarray(result[k]) for k in ("c", "parts", "stats"))
    if (
        c.shape != (16, 4, 2509)
        or parts.shape != (16, 4)
        or modes not in (164, 200)
        or stats.shape != (16, modes, 4)
        or not np.all(np.isfinite(c))
        or not np.all(np.isfinite(parts))
        or np.any(c[..., :2])
        or np.any(stats[..., 0])
        or not np.all(stats[..., 3] == 500)
        or np.any(stats[..., 1] <= stats[..., 2])
        or np.any(stats[..., 2] < 0)
    ):
        raise ArithmeticError("Invalid saved physical evaluation")
    np.testing.assert_allclose(parts[:, 3], recorded[:, 3], atol=1.0e-8, rtol=0)
    delta = np.max(np.abs(parts - recorded), axis=0)
    return delta.tolist()


def prepare_batch(
    args,
    *,
    refinement=True,
    phase_comparison=False,
    population=False,
    wide_thermal=False,
    return_unpack=False,
    node_design=None,
):
    """Set up the same physical and thermal inputs for both numerical studies."""
    import modax
    from boltzmann import stages
    from endpoint import Endpoint
    from target import build_target
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.options import Evolution
    from research.planck.hmc.operator.device.stages import interfaces
    from .step_limit import describe

    if phase_comparison and refinement:
        raise ValueError("Phase comparisons require the nominal step ceiling")
    modax.set_precision("single" if phase_comparison else "double")
    name = "physical-batch" if refinement else "common-grid"
    if phase_comparison:
        name = "phase-precision"
    log = begin(args.out, name, ["modax-solvers", "clipy-like"])
    x, recorded, ids, source = read(args.inputs, population=population)
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, _, score, _ = build_target(args.data, spec)
    kernel = describe()
    required_step = 0.0075 if refinement else 0.03
    if kernel["max_step"] != required_step or kernel.get("saves") != "selection":
        raise ValueError(f"Use selected outputs with a {required_step} ceiling")
    basic = Options(compact=True, early_system=True, drop_frozen=True, scan_phases=True)
    fine = replace(basic, tighten=0.04, max_steps=8192)
    log.update(
        names=names,
        input_sha256=digest(x),
        stream_sha256=source,
        rounds=ids.tolist(),
        components=["Plik", "Commander", "SimAll", "prior"],
        lens_reconstruction=False,
        batch=16,
        atomic_rates=True,
        options=dict(nominal=asdict(basic)),
        refinement=kernel,
        completed=0,
    )
    if refinement:
        log["options"]["refined"] = asdict(fine)
    snapshot(args.out, log)
    model = Evolution("rodas5p", align_events=True, descending=True, register_factors=True)
    # The two-worker producer feeds the external modax solver and requires
    # the same unprobed perturbation model as the split sampler.
    solver, log["model_s"] = measured(
        lambda y: Endpoint(
            y, 512, model, atomic_rates=True, external_ode=wide_thermal, node_design=node_design
        ),
        jnp.asarray(x[0, :2, :6]),
    )
    log["external_ode"] = solver.external_ode
    pe = solver.model.PE
    k = np.asarray(pe.k_axis_perturbations)
    log["wave_sha256"] = digest(k)
    encode, decode = interfaces(pe, Grid())
    before = time.perf_counter()
    if wide_thermal:
        from .thermal_values import endpoint_settings
        from .thermal_workers import parallel_background

        (cpu, unpack), log["host"] = parallel_background(solver.model, x[0, :, :6])
        log["endpoint_thermal"] = endpoint_settings(opacity=True, thermal_lu=True, batch_width=8)
    else:
        _, (native, _, _) = stages(solver.model, map_recombination=True)
        before = time.perf_counter()
        (cpu, unpack), log["host"] = paired_background(
            native, x[0, :, :6], dual=False, split=True, workers=2
        )
    prep = pipeline.prepare_pairs(unpack, encode)
    log["prepare_s"] = time.perf_counter() - before
    prepared = (log, x, recorded, solver, k, basic, decode, cpu, prep, score)
    return (*prepared, unpack) if return_unpack else prepared


def run(args, finish):
    log, x, recorded, solver, k, basic, decode, cpu, prep, score = prepare_batch(args)
    device = solver.gpu
    fine = replace(basic, tighten=0.04, max_steps=8192)
    before = time.perf_counter()
    project, geometry, optical = endpoint_sky(solver, decode, "packed")
    geometry = jax.block_until_ready(geometry)
    log.update(
        projection=optical.options(),
        thermal_setup_s=log["prepare_s"] + time.perf_counter() - before,
    )
    launch, log["double_build"] = finish(16 * len(k), comparison=True)
    wide, narrow = physical_kernel(k, 16, basic, launch)
    refined, _ = physical_kernel(k, 16, fine, None)
    engines = dict(wide=wide, two=narrow)
    snapshot(args.out, log)
    print("FP64 prepared", log["thermal_setup_s"], flush=True)

    @jax.jit
    def optics(rows, h, t, bg, context):
        c, jac = project(h, t, bg, context)
        if jac is not None:
            raise ValueError("Use primal-only optics")
        return c, score(rows, c)

    def prepare(i):
        return cpu(x[i, :, :6])

    def consume(i, thermal):
        ((physical, bg), transfer) = measured(prep, jax.device_put(thermal, device))
        rows = jax.device_put(x[i], device)
        if i < 6:
            if i == 0:
                log["cold_width"] = compare_width(0, physical, engines)
            log.setdefault("widths", []).append(compare_width(i, physical, engines))
        timing = dict(transfer_s=transfer)
        for name, integrate in (("nominal", wide), ("refined", refined)):
            (h, status), ode = measured(integrate, *physical)
            (c, parts), sky = measured(optics, rows, h, physical[-1], bg, geometry)
            if any(a.devices() != {device} for a in (c, parts, status)):
                raise RuntimeError("FP64 batch left the requested GPU")
            result = dict(c=c, parts=parts, stats=status)
            error = checked_result(result, recorded[i])
            timing[name] = dict(
                ode_s=ode,
                project_score_s=sky,
                component_max=error,
                trials=int(np.asarray(status[..., 1]).sum()),
                rejected=int(np.asarray(status[..., 2]).sum()),
            )
            save(args.out, f"{name}_{i:03d}", rows=x[i], recorded=recorded[i], **result)
            del h, c, parts, status, result
        timing["peak_bytes"] = device.memory_stats()["peak_bytes_in_use"]
        log["calls"][str(i)] = timing
        log["completed"] = i + 1
        snapshot(args.out, log)
        print(
            "Twin FP64",
            i + 1,
            len(x),
            *(round(timing[s]["ode_s"], 4) for s in ("nominal", "refined")),
            timing["refined"]["component_max"][:3],
            flush=True,
        )
        return None, dict(transfer_s=transfer)

    _, log["queue"] = pipeline.stream(list(range(len(x))), prepare, consume, overlap=True)
    log["end"] = time.time()
    snapshot(args.out, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    export = sub.add_parser("collect")
    export.add_argument("source", type=Path)
    export.add_argument("destination", type=Path)
    cuda = sub.add_parser("solve")
    for key in ("inputs", "data", "out", "nominal_overlay"):
        cuda.add_argument(key, type=Path)
    opts = p.parse_args()
    if opts.command == "collect":
        collect(opts.source, opts.destination)
    else:
        from .double_launch import compiler

        with compiler(opts.nominal_overlay) as build:
            run(opts, build)
