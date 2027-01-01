"""Replay two saved physical skies and their six input directions on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import compact_lens as lens
from .angular_bench import HEADER, accuracy, projection


def evaluate(data, optics, nout, sparse):
    n = optics.table.shape[1]

    def project(powers):
        raw = powers[:, :3, :n]
        phi = powers[:, 3, :n]
        if sparse:
            phi = lens.interpolate(optics, phi[:, optics.nodes.astype(jnp.int32) - 2])
        return lens.spectra(optics, raw, phi, nout)

    return jax.vmap(lambda t: jax.jvp(project, (data[0],), (t,)), out_axes=(None, 0))(data[1:])


def run(source, baseline):
    from score import make_force, pullback
    from target import build_target

    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("CPU replay requires JAX FP64")
    if hashlib.sha256(source.read_bytes()).hexdigest() != HEADER:
        raise ValueError("Require the checked ABCMB angular fixture")
    with np.load(source, allow_pickle=False) as f:
        rows = jnp.asarray(f["rows"])
        nout = int(f["nout"])
        data = jnp.asarray(f["spectra"])
        from . import angular
        from types import SimpleNamespace

        ss = SimpleNamespace(
            l_top=3762,
            lensing_ells=jnp.arange(2, 3763),
            lensing_mus=jnp.asarray(f["mu"]),
            lensing_ws=jnp.asarray(f["weight"]),
        )
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    _, _, scale, score, _ = build_target(baseline, spec)
    force = make_force(score)
    report = dict(
        input_sha256=HEADER, backend="cpu", jax=jax.__version__, positions=len(rows), directions=6
    )
    for label, dtype, sparse in [
        ("original", None, False),
        ("angle64", jnp.float64, False),
        ("angle32", jnp.float32, False),
        ("sparse64", jnp.float64, True),
        ("sparse32", jnp.float32, True),
    ]:
        if dtype is None:
            geometry = angular.geometry(ss)
            c, jac = projection("control", True, nout)(geometry, data)
        else:
            geometry = lens.build(dtype=dtype)
            c, jac = jax.jit(evaluate, static_argnums=(2, 3))(data, geometry, nout, sparse)
        parts, gx, gc = force(rows, c)
        gradient = np.asarray(pullback(gx, gc, jac))[:, :6] * scale[:6]
        if dtype is None:
            reference, derivative, old, base_force = c, jac, parts, gradient
        delta = np.asarray(parts - old)
        force_diff = np.linalg.norm(gradient - base_force, axis=1) / np.linalg.norm(
            base_force, axis=1
        )
        report[label] = dict(
            spectra=accuracy(np.asarray(c), np.asarray(reference)),
            columns=accuracy(np.asarray(jac), np.asarray(derivative)),
            terms=delta.tolist(),
            different_simall=int(np.count_nonzero(delta[:, 2])),
            max_abs_score=float(abs(delta.sum(1)).max()),
            relative_smooth_force=force_diff.tolist(),
        )
        print(label, report[label]["max_abs_score"], force_diff, flush=True)
        del geometry
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "baseline", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(run(a.source, a.baseline), indent=2, allow_nan=False) + "\n")
