"""Profile exact full-angle lensing layouts on identical physical powers."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from . import angular, angular_columns, angular_ffi
from . import angular_blocks as ab

HEADER = "1322623ee851f919e13e0eef942b1f1d7c59afb3c24fea5c779bc667f8733755"


def projection(method, joint, nout, kernel=None):
    """Prepare one optical map. Inputs 0:3 are unlensed TT, TE, EE. Input 3 is phi-phi."""
    if method not in ("control", "factored", "separate", "fused", "columns") or (
        method in ("fused", "columns")
    ) != (kernel is not None):
        raise ValueError("Unexpected angular method or kernel")

    def run(geom, data):
        if method == "columns" and joint:

            def columns(x):
                out = angular_columns.apply(geom, x[:, :3], x[:, 3], nout, kernel)
                return jnp.pad(out, ((0, 0), (0, 0), (2, 0))) * (2.7255e6) ** 2

            result = jax.vmap(columns, in_axes=1, out_axes=1)(data)
            return result[0], result[1:]

        def one(x):
            args = geom, x[:3], x[3], nout
            if method == "control":
                values = angular.correlate(*args, response=joint)
            else:
                values = ab.correlate(
                    *args, separate=method != "factored", response=joint, kernel=kernel
                )
            tt, te, ee, _, bb = values
            return jnp.pad(jnp.stack((tt, ee, bb, te)), ((0, 0), (2, 0))) * (2.7255e6) ** 2

        sky = jax.vmap(one)
        if not joint:
            return (sky(data[0]),)
        return jax.vmap(lambda v: jax.jvp(sky, (data[0],), (v,)), out_axes=(None, 0))(data[1:])

    return jax.jit(run)


def accuracy(value, ref):
    if not np.isfinite(value).all() or not np.isfinite(ref).all() or value.shape != ref.shape:
        raise ArithmeticError("Invalid angular outputs")
    ell = np.arange(value.shape[-1])
    weights = ell * (ell + 1) / (2 * np.pi)

    def norm(x):
        return np.linalg.norm((x * weights).reshape(*x.shape[:-2], -1), axis=-1)

    delta = value - ref
    return {
        "max_Dl_uK2": float(np.max(abs(delta * weights))),
        "max_Dl_by_channel": np.max(
            abs(delta * weights).reshape(-1, 4, len(ell)), axis=(0, 2)
        ).tolist(),
        "max_relative_l2": float(np.max(norm(delta) / norm(ref))),
    }


def run(
    path, output, count, device_kernel, *, host_launcher=None, batch_skies=False, attenuation=False
):
    if attenuation and not batch_skies:
        raise ValueError("Compare attenuation only on the grouped grid")
    if batch_skies and (not device_kernel or host_launcher is not None or count % 6):
        raise ValueError("Use complete six-round CUDA timing cycles for grouped skies")
    if not jax.config.x64_enabled or count < 0 or count % 2:
        raise ValueError("Require x64 and an even number of rounds")
    if hashlib.sha256(path.read_bytes()).hexdigest() != HEADER:
        raise ValueError("Use the archived physical power inputs")
    with np.load(path, allow_pickle=False) as f:
        data, rows, mu, w, nout = (f[k] for k in ("spectra", "rows", "mu", "weight", "nout"))
    if (
        data.shape != (7, 2, 4, 3761)
        or rows.shape != (2, 27)
        or mu.shape != (3833,)
        or int(nout) != 2507
    ):
        raise ValueError("Unexpected physical input")
    device = jax.devices()[0]
    start = perf_counter()
    ss = SimpleNamespace(
        lensing_mus=jnp.asarray(mu),
        lensing_ws=jnp.asarray(w),
        lensing_ells=jnp.arange(2, 3763),
        l_top=3762,
    )
    geom = jax.block_until_ready(angular.geometry(ss))
    report = {
        "device": device.device_kind,
        "backend": device.platform,
        "jax": jax.__version__,
        "inputs_sha256": HEADER,
        "geometry_s": perf_counter() - start,
        "geometry_bytes": sum(x.nbytes for x in geom),
    }
    output.mkdir(exist_ok=True, parents=True)
    methods = ["control", "factored", "separate"]
    kernels = {}
    if host_launcher is not None:
        if device_kernel or device.platform != "cpu" or count:
            raise ValueError("Host C++ replays are for CPU validation only")
        report["cpp_replay"] = True
        kernels["fused"] = angular_ffi.differentiated(host_launcher(1))
        kernels["columns"] = host_launcher(data.shape[0])
        methods.extend(("fused", "columns"))
    if device_kernel and device.platform != "gpu":
        raise ValueError("The CUDA angular kernel needs a GPU")
    if device_kernel and not attenuation:
        stamp = perf_counter()
        kernels["fused"] = angular_ffi.make_call()
        kernels["columns"] = angular_ffi.launcher(data.shape[0])
        report["binding_s"] = perf_counter() - stamp
        methods.extend(("fused", "columns"))
    if attenuation:
        from . import angular_batch

        methods = ["control", "ratio", "offset"]
        grid = {}
        report["control"] = "grouped FP64, direct exponential"
        stamp = perf_counter()
        for name, mode in zip(methods, ("exp", "ratio", "offset"), strict=True):
            grid[name] = (
                angular_ffi.differentiated(angular_batch.launcher(1, fold=2, attenuation=mode)),
                angular_batch.launcher(data.shape[0], fold=2, attenuation=mode),
            )
        report["grouped_binding_s"] = perf_counter() - stamp
    elif batch_skies:
        from . import angular_batch

        methods = ["control", "neighbors", "pair"]
        report["control"] = "per-sky CUDA with explicit columns"
        grid = {"control": (kernels["fused"], kernels["columns"])}
        stamp = perf_counter()
        for fold, name in enumerate(methods[1:], 1):
            grid[name] = (
                angular_ffi.differentiated(angular_batch.launcher(1, fold=fold)),
                angular_batch.launcher(data.shape[0], fold=fold),
            )
        report["grouped_binding_s"] = perf_counter() - stamp
    for joint, mode in ((False, "value"), (True, "joint")):
        args = geom, jax.block_until_ready(jnp.asarray(data if joint else data[:1]))
        results = report[mode] = {}
        calls = {}
        control = None
        for method in methods:
            # The two CUDA paths share the value kernel. Repeating it
            # gives a second timing control at a different clock position.
            name = "fused" if method == "columns" and not joint else method
            if batch_skies:
                name = "columns" if joint else "fused"
                fn = projection(name, joint, int(nout), grid[method][int(joint)])
            else:
                fn = projection(name, joint, int(nout), kernels.get(name))
            t0 = perf_counter()
            call = calls[method] = fn.lower(*args).compile()
            t1 = perf_counter()
            raw = jax.block_until_ready(call(*args))
            t2 = perf_counter()
            values = jax.device_get(raw)
            if method == "control":
                control = values
            metrics = [accuracy(x, y) for x, y in zip(values, control, strict=True)]
            if max(x["max_relative_l2"] for x in metrics) > 1.0e-8:
                raise ArithmeticError("Invalid lensing output or derivative")
            record = results[method] = {
                "compile_s": t1 - t0,
                "first_s": t2 - t1,
                "temp_bytes": int(call.memory_analysis().temp_size_in_bytes),
                "errors": metrics,
                "seconds": [],
            }
            dump = {"rows": rows, "c": values[0]}
            if joint:
                dump["jac"] = values[1]
                with np.load(output / f"value-{method}.npz", allow_pickle=False) as f:
                    record["joint_vs_value"] = accuracy(values[0], f["c"])
            np.savez(output / f"{mode}-{method}.npz", **dump)
            print(
                mode,
                method,
                "first",
                round(t2 - t1, 5),
                "relative",
                metrics[-1]["max_relative_l2"],
                flush=True,
            )
        for i in range(count):
            shift = (i // 2) % len(methods)
            order = methods[shift:] + methods[:shift]
            for method in order if i % 2 == 0 else order[::-1]:
                t0 = perf_counter()
                raw = jax.block_until_ready(calls[method](*args))
                elapsed = perf_counter() - t0
                with np.load(output / f"{mode}-{method}.npz", allow_pickle=False) as f:
                    for k, x in zip(("c", "jac"), raw):
                        np.testing.assert_array_equal(x, f[k])
                results[method]["seconds"].append(elapsed)
        if count:
            baseline = np.array(results["control"]["seconds"])
            for method, item in results.items():
                t = np.array(item["seconds"])
                item.update(
                    median_s=float(np.median(t)), median_ratio=float(np.median(baseline / t))
                )
        (output / "timings.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        del calls, call
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--batch-skies", action="store_true")
    p.add_argument("--attenuation", action="store_true")
    a = p.parse_args()
    run(a.inputs, a.output, a.count, a.cuda, batch_skies=a.batch_skies, attenuation=a.attenuation)
