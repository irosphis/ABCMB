"""Exercise the device inner loop as host C++ on two saved physical spectra and responses."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from . import angular, angular_ffi
from .angular_bench import HEADER, accuracy, projection

CASES = {"offset": None, "residual": 1.0, "window": 0.125}


def run(source, out):
    from .test_angular_batch import checked_launch

    if hashlib.sha256(source.read_bytes()).hexdigest() != HEADER:
        raise ValueError("Use the archived ABCMB angular input")
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use an FP64 CPU process")
    out.mkdir(exist_ok=False)
    with np.load(source) as f:
        data, rows, mu, w, nout = (f[k] for k in ("spectra", "rows", "mu", "weight", "nout"))
    ss = SimpleNamespace(
        lensing_mus=jnp.asarray(mu),
        lensing_ws=jnp.asarray(w),
        lensing_ells=jnp.arange(2, 3763),
        l_top=3762,
    )
    result = dict(source=HEADER, directions=6, jax=jax.__version__, backend="cpu", skies=2)
    with tempfile.TemporaryDirectory() as tmp:
        for op, fraction in CASES.items():
            calls = []
            geom = jax.block_until_ready(angular.geometry(ss, fraction=fraction))
            bind = checked_launch(
                Path(tmp), 1, 2, calls, attenuation="offset" if op == "offset" else "residual"
            )
            func = projection(
                "fused", True, int(nout), angular_ffi.differentiated(bind, residual=op != "offset")
            )
            c, jac = map(np.asarray, func(geom, jnp.asarray(data)))
            if len(calls) != 1:
                raise ValueError("Expected one C++ invocation for the two skies")
            np.savez(out / (op + ".npz"), c=c, jac=jac, rows=rows)
            if op == "offset":
                base, directions = c, jac
            reference = projection("control", True, int(nout))
            cr, jr = map(np.asarray, reference(geom, jnp.asarray(data)))
            result[op] = dict(
                table_bytes=geom[0].nbytes,
                C=accuracy(c, base),
                dC=accuracy(jac, directions),
                reference_C=accuracy(c, cr),
                reference_dC=accuracy(jac, jr),
            )
            del func, geom, reference
            jax.clear_caches()
    (out / "physical-angle-host.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def scores(folder, data):
    from score import make_force, pullback
    from target import build_target

    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Score on the FP64 CPU backend")
    report = json.loads((folder / "physical-angle-host.json").read_text())
    if report["source"] != HEADER:
        raise ValueError("Unexpected source")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    _, _, scale, score, _ = build_target(data, spec)
    evaluate = make_force(score)
    for op in CASES:
        with np.load(folder / (op + ".npz")) as f:
            x, c, jac = (f[name] for name in ("rows", "c", "jac"))
        if x.shape != (2, 27) or jac.shape != (6, 2, 4, 2509) or jac.shape[1:] != c.shape:
            raise ValueError("Invalid physical sky and directions")
        parts, gx, gc = evaluate(jnp.asarray(x), jnp.asarray(c))
        force = np.asarray(pullback(gx, gc, jnp.asarray(jac)))[:, :6] * scale[:6]
        if op == "offset":
            rows, base, directions = x, parts, force
        np.testing.assert_array_equal(x, rows)
        delta = np.asarray(parts - base)
        err = np.linalg.norm(force - directions, axis=1) / np.linalg.norm(directions, axis=1)
        report[op]["planck"] = dict(
            delta=delta.tolist(),
            max_abs_total=float(abs(delta.sum(axis=-1)).max()),
            different_lowe=int(np.count_nonzero(delta[:, 2])),
            scaled_force_relative=err.tolist(),
        )
        print(op, report[op]["planck"], flush=True)
        np.savez(folder / ("score-" + op + ".npz"), rows=x, c=c, parts=parts)
    (folder / "residual-host.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("compute", "score"))
    p.add_argument("source", type=Path)
    p.add_argument("out_or_data", type=Path)
    a = p.parse_args()
    (run if a.action == "compute" else scores)(a.source, a.out_or_data)
