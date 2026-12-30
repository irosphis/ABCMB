"""Measure the complete two-moment lensing potential on physical ABCMB inputs."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from . import lens_map, limber_bench, limber_sweep

INPUT = "9e757c346bfc856508dcedb90457bfb206c92605a6e0356480fa3ac5f1514529"


def program(ss, *, joint, launch=None):
    if launch is None and joint:
        return limber_bench.evaluate(ss, True)

    def run(maps, inputs):
        pt, bg, p = jax.tree.map(lambda x: x[0], inputs)
        if launch is None:
            lens = lens_map.LinearLens(ss, maps)

            def single(t, b, params):
                return lens_map.potential(lens, ss.lensing_ells, t, b, params, bounded=True)

            return (jax.vmap(single)(pt, bg, p),)
        seed = jax.tree.map(lambda x: x[1:], inputs) if joint else None
        pp, dpp = limber_sweep.evaluate(ss, maps, pt, (bg, p), launch, tangents=seed)
        return (pp, dpp) if joint else (pp,)

    return jax.jit(run)


def error(a, b):
    delta = a - b
    norm = lambda x: np.linalg.norm(x, axis=-1)
    if not np.isfinite(delta).all() or np.any(norm(b) <= 0):
        raise ArithmeticError("Invalid moment output")
    return {"relative": float(np.max(norm(delta) / norm(b))), "absolute": float(np.max(abs(delta)))}


def replay(path, out, count, launcher):
    if count < 0 or count % 2 or not jax.config.x64_enabled:
        raise ValueError("Use x64 and an even number of repetitions")
    if hashlib.sha256(path.read_bytes()).hexdigest() != INPUT:
        raise ValueError("Unexpected physical inputs")
    ss, _, maps, data = limber_bench.load(path)
    device = jax.devices()[0]
    summary = {
        "device": device.device_kind,
        "backend": device.platform,
        "input_sha256": INPUT,
        "jax": jax.__version__,
    }
    out.mkdir(exist_ok=True, parents=True)
    for joint, key in ((False, "value"), (True, "joint")):
        args = jax.block_until_ready((maps, data if joint else jax.tree.map(lambda a: a[:1], data)))
        t0 = perf_counter()
        launch = launcher(5 if joint else 1)
        meta = summary[key] = {"binding_s": perf_counter() - t0}
        calls = {}
        results = {}
        for name, op in (("panels", None), ("sweep", launch)):
            run = program(ss, joint=joint, launch=op)
            t0 = perf_counter()
            fn = calls[name] = run.lower(*args).compile()
            t1 = perf_counter()
            raw = jax.block_until_ready(fn(*args))
            t2 = perf_counter()
            values = results[name] = jax.device_get(raw)
            if values[0].shape != (2, 3761) or np.any(values[0] <= 0):
                raise ValueError("Invalid potential")
            if joint and values[1].shape != (6, 2, 3761):
                raise ValueError("Invalid potential response")
            control = results["panels"]
            metrics = [error(x, y) for x, y in zip(values, control, strict=True)]
            np.testing.assert_allclose(values[0], control[0], rtol=1e-10, atol=0)
            if joint:
                np.testing.assert_allclose(
                    values[1] / control[0], control[1] / control[0], rtol=1e-9, atol=1e-9
                )
            rec = meta[name] = {
                "compile_s": t1 - t0,
                "first_s": t2 - t1,
                "temp_bytes": int(fn.memory_analysis().temp_size_in_bytes),
                "errors": metrics,
                "seconds": [],
            }
            dump = {"pp": values[0]}
            if joint:
                dump["dpp"] = values[1]
                with np.load(out / f"value-{name}.npz", allow_pickle=False) as prev:
                    rec["joint_vs_value"] = error(values[0], prev["pp"])
            np.savez(out / f"{key}-{name}.npz", **dump)
            print(
                key,
                name,
                "first",
                round(t2 - t1, 5),
                "relative",
                metrics[-1]["relative"],
                flush=True,
            )
        for i in range(count):
            order = ("panels", "sweep")
            for name in order if i % 2 == 0 else order[::-1]:
                start = perf_counter()
                raw = jax.block_until_ready(calls[name](*args))
                meta[name]["seconds"].append(perf_counter() - start)
                for x, y in zip(raw, results[name], strict=True):
                    np.testing.assert_array_equal(x, y)
        if count:
            for name in calls:
                meta[name]["median_s"] = float(np.median(meta[name]["seconds"]))
            meta["paired_speedup"] = float(
                np.median(np.asarray(meta["panels"]["seconds"]) / meta["sweep"]["seconds"])
            )
        (out / "timings.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--host", action="store_true")
    args = p.parse_args()
    if args.host:
        from .test_limber_sweep import host_launch

        if jax.default_backend() != "cpu" or args.count:
            p.error("Run the host replay on CPU with --count 0")
        with tempfile.TemporaryDirectory() as tmp:
            replay(args.path, args.out, 0, lambda rows: host_launch(Path(tmp), rows))
    else:
        if jax.default_backend() != "gpu":
            p.error("The fused Limber benchmark needs a GPU")
        replay(args.path, args.out, args.count, limber_sweep.make_call)
