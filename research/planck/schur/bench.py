"""GPU timings for a chord preconditioner, using the saved physical Jacobians.
The 36-RHS recurrence isolates linear algebra. Physical sampling is timed separately.
"""

import json
import time
import traceback
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils import fixediter_kvaerno5 as fk
from fused import fused_apply

OUT = Path("out")
MODES = ("original", "schur", "pallas")


def triton_solve(factors, b, tails):
    core = fk.hierarchy_layout(b.size, tails)[0]
    return fused_apply(factors, b, tails, core)


def linear_ops(mode, layout, tails):
    if mode == "original":
        return (lambda M: fk.structured_inverse(M, layout)), (lambda inverse, b: inverse @ b)
    apply = triton_solve if mode == "pallas" else fk.hierarchy_apply
    return (lambda M: fk.hierarchy_factor(M, tails)), (lambda factors, b: apply(factors, b, tails))


def batch(f):
    return jax.jit(jax.vmap(jax.vmap(f)))


def rel(a, b):
    return float(
        np.max(
            np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1)
            / np.linalg.norm(np.asarray(b), axis=-1)
        )
    )


def setup(mode, layout, tails, M, b, answer):
    build, apply = linear_ops(mode, layout, tails)
    make = batch(build)
    factors = jax.block_until_ready(make(M))
    y = batch(apply)(factors, b)
    error = rel(y, answer)
    assert np.isfinite(error) and error < 1e-9

    def jvp(f, b):
        return jax.jvp(lambda z: apply(f, z), (b,), (jnp.flip(b),))[1]

    grad = batch(jvp)(factors, b)
    gt = np.linalg.solve(np.asarray(M), np.asarray(b)[..., ::-1, None])[..., 0]
    jerr = rel(grad, gt)
    assert np.isfinite(jerr) and jerr < 1e-9

    def repeated(fac, b):
        value = b
        for _ in range(36):
            value = b + 1.0e-7 * apply(fac, value)
        return value

    run = batch(repeated)
    combined = batch(lambda M, b: repeated(build(M), b))
    v = jax.block_until_ready(run(factors, b))
    joint = jax.block_until_ready(combined(M, b))
    assert np.isfinite(v).all() and rel(joint, v) < 1.0e-9
    funcs = dict(build=(make, (M,)), apply36=(run, (factors, b)), combined=(combined, (M, b)))
    info = dict(
        error=error, jvp_error=jerr, factor_bytes=sum(a.nbytes for a in jax.tree.leaves(factors))
    )
    return funcs, info, v


def clock(fn, args):
    jax.block_until_ready(args)
    t = time.perf_counter()
    for _ in range(24):
        y = fn(*args)
    jax.block_until_ready(y)
    return (time.perf_counter() - t) * 1000 / 24


def main():
    dev = jax.devices()[0]
    assert dev.platform == "gpu" and jax.config.x64_enabled
    d = np.load("layout.npz")
    layout = fk.jacobian_structure(d["pattern"])
    tails = tuple(map(tuple, d["tails"].tolist()))
    n = len(d["pattern"])
    jac = d["jac"].reshape(-1, n, n)
    assert not np.any(d["pattern"] & fk.hierarchy_dropped(n, tails))
    # Repeat a subset to match 101 wave numbers x 2 cosmologies exactly.
    select = (np.arange(202) % len(jac)).reshape(101, 2)
    M = np.eye(n) - 0.26 * 0.001 * jac[select]
    b = np.random.default_rng(20261213).normal(size=M.shape[:-1])
    exact = np.linalg.solve(M, b[..., None])[..., 0]
    M, b = jax.device_put((M, b))
    kernels = {}
    report = dict(
        device=dev.device_kind, shape=M.shape, unique=len(jac), measurements={}, failures={}
    )
    OUT.mkdir(exist_ok=True)
    for mode in MODES:
        try:
            funcs, entry, v = setup(mode, layout, tails, M, b, exact)
            if mode == "original":
                ref = v
            entry["recurrence_rel_l2"] = rel(v, ref)
            assert entry["recurrence_rel_l2"] < 1.0e-9
            print(mode, entry, flush=True)
            report["measurements"][mode] = entry
            kernels[mode] = funcs
        except Exception as err:
            traceback.print_exc(limit=5)
            report["failures"][mode] = str(err)[:500]
            if mode != "pallas":
                raise
    modes = list(kernels)
    for kind in ("build", "apply36", "combined"):
        times = {mode: [] for mode in modes}
        for i in range(12):
            k = i % len(modes)
            for mode in modes[k:] + modes[:k]:
                f, args = kernels[mode][kind]
                times[mode].append(clock(f, args))
        for mode, x in times.items():
            med = float(np.median(x))
            report["measurements"][mode][kind] = dict(samples_ms=x, median_ms=med)
            print(kind, mode, med, flush=True)
    choice = min(modes[1:], key=lambda key: report["measurements"][key]["combined"]["median_ms"])
    report["selected"] = choice
    (OUT / "algebra.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("selected compact implementation", choice, flush=True)
    try:
        relevant = {}
        for mode in modes:
            f, args = kernels[mode]["apply36"]
            hlo = f.lower(*args).compile().as_text()
            relevant[mode] = [
                line[:512]
                for line in hlo.splitlines()
                if " fusion(" in line or " custom-call(" in line
            ][:250]
        (OUT / "operators.json").write_text(json.dumps(relevant, indent=2))
        options = jax.profiler.ProfileOptions()
        options.host_tracer_level = 0
        options.python_tracer_level = 0
        options.enable_hlo_proto = False
        f, args = kernels["original"]["combined"]
        with jax.profiler.trace("profile", profiler_options=options):
            clock(f, args)
    except Exception:
        traceback.print_exc(limit=3)


if __name__ == "__main__":
    main()
