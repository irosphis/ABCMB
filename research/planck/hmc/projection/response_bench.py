"""Replay only the full-angle lensing calculation on archived physical inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from .angular import correlate, geometry


def projection(nout, take, response):
    def run(geom, data):
        def lens(x):
            tt, te, ee, _, bb = correlate(geom, x[:3], x[3], nout, response=response)
            c = jnp.stack([tt, ee, bb, te])[:, take]
            return jnp.pad(c, ((0, 0), (2, 0))) * (2.7255e6) ** 2

        sky = jax.vmap(lens)
        return jax.vmap(lambda v: jax.jvp(sky, (data[0],), (v,)), out_axes=(None, 0))(data[1:])

    return jax.jit(run)


def run(source, output, count):
    if not jax.config.x64_enabled or count < 2 or count % 2:
        raise ValueError("Require FP64 and an even number of paired repeats")
    output.mkdir(exist_ok=True, parents=True)
    device = jax.devices()[0]
    with np.load(source, allow_pickle=False) as f:
        data, rows, mu, weights, take, nout = (
            f[k] for k in ("spectra", "rows", "mu", "weight", "take", "nout")
        )
    if (
        data.shape != (7, 2, 4, 3761)
        or data.dtype != np.float64
        or not np.isfinite(data).all()
        or rows.shape != (2, 27)
        or mu.shape != (3833,)
        or weights.shape != mu.shape
        or int(nout) != 2507
        or not np.array_equal(take, np.arange(2507))
    ):
        raise ValueError("Require two complete skies, their six directions and the full quadrature")
    ss = SimpleNamespace(
        lensing_mus=jnp.asarray(mu),
        lensing_ws=jnp.asarray(weights),
        lensing_ells=jnp.arange(2, 3763),
        l_top=3762,
    )
    t0 = time.perf_counter()
    args = jax.block_until_ready((geometry(ss), jnp.asarray(data)))
    report = dict(
        device=device.device_kind,
        backend=device.platform,
        jax=jax.__version__,
        inputs_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        setup_s=time.perf_counter() - t0,
    )
    methods, values = {}, {}
    for key in ("base", "response"):
        fn = projection(int(nout), take, key == "response")
        t0 = time.perf_counter()
        compiled = methods[key] = fn.lower(*args).compile()
        t1 = time.perf_counter()
        values[key] = jax.block_until_ready(compiled(*args))
        t2 = time.perf_counter()
        stats = compiled.memory_analysis()
        report[key] = dict(
            build_s=t1 - t0, first_s=t2 - t1, seconds=[], temporary_bytes=stats.temp_size_in_bytes
        )
        c, jac = values[key]
        if c.shape != (2, 4, 2509) or jac.shape != (6, *c.shape):
            raise ValueError("Expected six independent physical tangent columns")
        np.savez(output / (key + ".npz"), rows=rows, c=c, jac=jac)
        print(key, "setup", report[key], flush=True)
    for i in range(count):
        for key in reversed(methods) if i % 2 else methods:
            t0 = time.perf_counter()
            raw = jax.block_until_ready(methods[key](*args))
            report[key]["seconds"].append(time.perf_counter() - t0)
            for a, b in zip(raw, values[key], strict=True):
                np.testing.assert_array_equal(a, b)
        print("pair", i, *(report[k]["seconds"][-1] for k in methods), flush=True)
    for key in methods:
        rec = report[key]
        rec["mean_s"] = float(np.mean(rec["seconds"]))
    for key, ref, new in zip(
        ("primal", "columns"), values["base"], values["response"], strict=True
    ):
        ref, new = np.asarray(ref), np.asarray(new)
        ell = np.arange(2509)
        scale = ell * (ell + 1) / (2.0 * np.pi)

        def norm(v):
            return np.linalg.norm((v * scale).reshape(*v.shape[:-2], -1), axis=-1)

        report[key] = dict(
            max_abs_Dell=float(np.max(abs((new - ref) * scale))),
            relative_Dell=(norm(new - ref) / norm(ref)).tolist(),
        )
    report["speed_ratio"] = report["base"]["mean_s"] / report["response"]["mean_s"]
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("ratio", report["speed_ratio"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=6)
    args = p.parse_args()
    run(args.source, args.output, args.count)
