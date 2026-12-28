"""Time the upstream Diffrax solve and the cooperative CUDA solver in fresh processes."""

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from research.planck.hmc.operator.device.binding import make_call
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.options import Evolution
from research.planck.hmc.operator.device.stages import interfaces

from endpoint import Endpoint

from .background import encode as clock_inputs
from .diffrax_control import UPSTREAM, native_evolver, native_stage
from .measure import (
    FIELDS,
    begin,
    digest,
    inputs,
    measured,
    record,
    save,
    snapshot,
    timed,
)


def run(args):
    cache = args.cache
    cache.mkdir(exist_ok=True, parents=True)
    out = args.out
    custom = args.backend in ("cuda", "phase", "tight")
    report = begin(out, args.backend, ["equinox", "diffrax"])
    rows = next(inputs())[1][:, :6]
    engine, report["setup_s"] = measured(Endpoint, jnp.asarray(rows))
    pe = engine.model.PE
    waves = np.asarray(pe.k_axis_perturbations)
    if waves.shape != (200,):
        raise ValueError("Expected the 200-mode sparse k grid")
    report["wave_sha256"] = digest(waves)
    report["settings"] = {
        k: float(pe.specs[k])
        for k in pe.specs
        if k.startswith(("rtol_", "atol_")) and k.endswith("_PE")
    }
    report["settings"].update(
        {
            k: float(pe.specs[k])
            for k in ("k_split_PE", "k_limber_start", "dtmax_PE", "max_steps_PE")
        }
    )
    # The modax reader rescales homogeneous equations to match these exact
    # tolerance tiers. Refuse a mismatched fixture rather than comparing defaults.
    expected = {
        "k_split_PE": 0.01,
        "k_limber_start": 0.502320979961485,
        "dtmax_PE": 0.03,
        "max_steps_PE": 2048,
    }
    for region, rel, abs_ in (
        ("small", 1e-5, 1e-10),
        ("large", 1e-4, 1e-6),
        ("limber", 1e-3, 1e-5),
    ):
        expected[f"rtol_{region}_k_PE"] = rel
        expected[f"atol_{region}_k_PE"] = abs_
    if any(report["settings"][k] != v for k, v in expected.items()):
        raise ValueError("The shared time step or error settings have changed")
    grid = Grid()
    encode, _ = interfaces(pe, grid)
    config = Evolution(
        "rodas5p",
        align_events=True,
        descending=True,
        register_factors=True,
        phase_limit=args.backend == "phase",
        refinement=2 if args.backend == "tight" else 0,
    )
    launch = {}
    if not custom:
        method = "fixediter_kvaerno5" if args.backend == "upstream" else "kvaerno5"
        report.update(upstream=UPSTREAM, method=method, chunk=args.chunk)
        native = native_evolver(args.upstream, pe, method)
    else:
        report.update(evolution=config.__dict__)
    snapshot(out, report)
    for label, rows, dual in inputs(not args.no_fd):
        n = 0 if label.startswith("fd_") else args.warm
        x = jax.device_put(rows[:, :6])
        (z, dz, _), bg = timed(engine.background, (x, dual))
        row = {"background": bg}
        if custom:
            physical, row["encode"] = timed(encode, (z, dz), n)
            folder = cache / "packed"
            folder.mkdir(exist_ok=True)
            if args.backend == "cuda":
                save(folder, label, k=waves, rows=rows, **dict(zip(FIELDS, physical, strict=True)))
            else:
                with np.load(folder / (label + ".npz")) as f:
                    for key, data in zip(FIELDS, physical, strict=True):
                        np.testing.assert_array_equal(f[key], np.asarray(data))
            if dual and args.backend == "cuda":
                np.save(cache / "clock.npy", np.asarray(clock_inputs(pe, z, dz)))
            if dual not in launch:
                start = time.perf_counter()
                launch[dual] = make_call(pe, grid, 4 if dual else 0, warp=True, evolution=config)
                row["bind_s"] = time.perf_counter() - start
            (h, status), row["evolution"] = timed(
                launch[dual], (*physical, pe.k_axis_perturbations), n
            )
            del physical
        else:
            if label == "value":
                if method == "fixediter_kvaerno5":
                    native, report["probe_s"] = measured(native.probe_structure, z, True)
                solve = native_stage(native, args.chunk)
            h, row["evolution"] = timed(solve, (z, dz), n)
            status = None
        record(out, cache, report, label, h, status, row)
        del z, dz, h
    report.update(end=time.time())
    snapshot(out, report)
    if args.scale_time:
        if args.backend != "cuda":
            raise ValueError("Batch sweep expects the reference CUDA backend")
        from .scaling import prepare, sweep

        prepare(cache, waves, engine.background, encode)

        def bind(dual, count):
            return jax.jit(lambda *values: launch[dual](*values, pe.k_axis_perturbations))

        sweep(out, cache, report, waves, bind, deadline=report["start"] + args.scale_time)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("cuda", "phase", "tight", "upstream", "diffrax"))
    p.add_argument("out", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--no-fd", action="store_true")
    p.add_argument("--scale-time", type=float, default=0.0)
    p.add_argument("--warm", type=int, default=3)
    args = p.parse_args()
    if args.backend in ("upstream", "diffrax") and not args.upstream:
        p.error("Pass the pinned upstream source directory")
    run(args)
