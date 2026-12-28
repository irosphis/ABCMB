"""Count actual work in the fixed DISCO reference through its modax statistics."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from discocmb.grids import _grids as grids
from discoeb.solver import _solver as solver
from discoeb.solver import _kernel as kernel

from common import measured
from disco_reference import LineOfSightSources, WEIGHTS, cosmology
from discoeb import solve_eb

EXTRA = (LineOfSightSources,)
KEEP = (LineOfSightSources.keep,)


def reference_grid():
    fid = cosmology(np.array([0.02237, 0.12, 0.674, 7.67, np.log(21.), 0.9649]))
    cmb = grids.solve_modes(grids.k_grid(
        fid, n=128, mode="ode", k_min=grids.K_MIN, k_max=grids.K_MAX_CMB))
    waves = np.sort(np.concatenate([cmb, grids.LENSING_MODES]))
    times = grids.scale_factors(fid, grids.tau_grid(fid, cmb, 600))
    return waves[waves <= 1.2], times


def prepare(rows, k, a):
    objects = [cosmology(x) for x in rows]
    model, pool = solver._batch_of(objects)
    columns = solver._columns(pool, model)
    if solver._overrides(objects, columns, model, EXTRA):
        raise ValueError("Unexpected override in reference cosmology")
    prepared = solver._prepare_solve(model, pool, k, EXTRA, columns)
    names = solver._flat_names(KEEP)
    background = prepared.kernels.output_names
    own = tuple(n for n in names if n not in background)
    if not own or len(own) == len(names) or a[0] < solver.A_START or np.any(np.diff(a) <= 0):
        raise ValueError("Unexpected CMB observable layout or time grid")
    first = int(a[0] > solver.A_START)
    save = jnp.asarray(np.r_[solver.A_START, a] if first else a)
    n = prepared.kernels.n
    hook = solver._keep_hook(prepared.cosmology_model, EXTRA, own)
    reads = solver._hook_reads(prepared.cosmology_model, EXTRA, own, n)
    summary = dict(states=n, background_states=prepared.y0.shape[-1]-n, retained=list(own),
                   background_names=list(background), saved_states=list(map(int, reads)),
                   n_k=len(k), n_save=len(a), count=len(rows), order="k, cosmology",
                   rtol=solver.PERTURB_RTOL, atol=solver.PERTURB_ATOL,
                   max_steps=solver.PERTURB_MAX_STEPS, fused=kernel.FUSE_STAGES)
    def run(params, y0, times, weights=True):
        back, perturb = solver._launch(
            prepared, params, y0, times, rtol=solver.PERTURB_RTOL, atol=solver.PERTURB_ATOL,
            first_step=solver.PERTURB_FIRST_STEP, max_steps=solver.PERTURB_MAX_STEPS,
            error_weights=WEIGHTS if weights else None,
            save_hook=hook, save_states=reads, save_history=False, background_history=True,
            return_stats=True)
        raw = perturb[1].reshape(len(k), len(rows), times.shape[0], len(own))
        own_data = jnp.transpose(raw[:, :, first:], (1, 3, 0, 2))
        saved = back[1][:, first:]
        by_name = {name: own_data[:, i] for i, name in enumerate(own)}
        for name in names:
            if name in background:
                by_name[name] = jnp.broadcast_to(saved[:, None, :, background.index(name)],
                                                 (len(rows), len(k), len(a)))
        return jnp.stack([by_name[name] for name in names], 1), back[-1], perturb[-1]
    return summary, run, (prepared.params, prepared.y0, save)


def summarize(stats):
    result = {}
    for name, data in stats.items():
        x = np.asarray(data)
        result[name] = dict(total=int(x.sum()), min=int(x.min()), max=int(x.max()),
                            median=float(np.median(x)), p90=float(np.percentile(x, 90)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--modes", type=Path, help="Optional ABCMB k array for a second workload")
    p.add_argument("--unweighted", action="store_true")
    p.add_argument("--preflight", action="store_true", help="Check preparation only on a small grid")
    args = p.parse_args()
    if not jax.config.x64_enabled:
        raise RuntimeError("Enable FP64 in JAX for reference preprocessing")
    with np.load(args.inputs) as data:
        rows = data["rows"][0, :, :6].copy()
        rows[:, 3] = data["z_reion"][0]
    if args.preflight:
        info, _, _ = prepare(rows, np.geomspace(1.e-3, 1., 11), np.geomspace(1.e-4, 1., 8))
        print("Prepared", info)
        return
    if jax.default_backend() != "gpu":
        raise RuntimeError("Expect GPU for work count")
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    k, a = reference_grid()
    assert (len(k), len(a)) == (164, 600)
    cases = [("reference", k, True)]
    if args.unweighted:
        cases.append(("unweighted", k, False))
    if args.modes:
        cases.append(("abcmb_waves", np.load(args.modes), True))
    report = dict(device=jax.devices()[0].device_kind, grid_s=time.perf_counter()-start,
                  versions={n: version(n) for n in ("jax", "modax-solvers", "disco-eb", "disco-cmb")},
                  studies={})
    print("Grid", report, flush=True)
    for key, waves, use_weights in cases:
        t = time.perf_counter()
        info, fn, call = prepare(rows, waves, a)
        print("Prepared", key, info, flush=True)
        work = jax.jit(lambda *v: fn(*v, weights=use_weights))
        info.update(setup_s=time.perf_counter()-t, weighted=use_weights)
        (src, bg, stats), cold = measured(work, *call)
        info.update(cold_s=cold, warm_s=[], background=summarize(bg), perturbations=summarize(stats))
        for _ in range(6):
            (v, b, s), cost = measured(work, *call)
            info["warm_s"].append(cost)
            np.testing.assert_array_equal(v, src)
            for name in stats:
                np.testing.assert_array_equal(s[name], stats[name])
        if not np.isfinite(np.asarray(src)).all():
            raise ArithmeticError("Nonfinite source history")
        info.update(median_s=float(np.median(info["warm_s"])))
        np.savez(args.out/f"{key}.npz", k=waves, a=a, rows=rows, **stats,
                 **{"bg_"+n: x for n, x in bg.items()})
        report["studies"][key] = info
        def snapshot():
            path = args.out/"summary.json"
            temp = path.with_suffix(".part")
            temp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            temp.replace(path)
        snapshot()
        print(key, info["median_s"], info["perturbations"], flush=True)
        if key == "reference":
            def public(x):
                return solve_eb([cosmology(r) for r in x], waves, a,
                                extra=EXTRA, keep=KEEP, error_weights=WEIGHTS)
            check = jax.jit(public)
            other, info["public_cold_s"] = measured(check, rows)
            info["public_warm_s"] = [measured(check, rows)[1] for _ in range(6)]
            error = np.asarray(other)-np.asarray(src)
            norm = np.linalg.norm(np.asarray(other), axis=(-1, -2))
            info.update(agreement=np.max(np.linalg.norm(error, axis=(-1, -2))/
                                         np.maximum(norm, 1.e-30), axis=0).tolist(),
                        max_abs=float(np.max(abs(error))))
            print("Checked public", info["public_warm_s"], info["agreement"], flush=True)
            snapshot()


if __name__ == "__main__":
    main()
