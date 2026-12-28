"""Run all saved ABCMB histories through the same FP64 projector and Planck target."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces
from target import build_target

from endpoint import Endpoint
from projection.radial import projector
from score import make_force, pullback

from .measure import FIELDS, begin, digest, inputs, measured, save, snapshot, timed


def run(out, cache, data, names):
    report = begin(out, "score")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    order, _, scale, score, _ = build_target(data, spec)
    force = make_force(score)
    solver, report["setup_s"] = measured(Endpoint, jnp.asarray(next(inputs())[1][:, :6]))
    encode, decode = interfaces(solver.model.PE, Grid())
    report.update(
        parameters=order,
        scales=np.asarray(scale).tolist(),
        projection=solver.projection.options(),
        components=["Plik", "Commander", "SimAll", "prior"],
    )
    project = {}
    manifests = {}
    for name in names:
        summary = out.parent / name / "summary.json"
        if summary.exists():
            manifests[name] = json.loads(summary.read_text())
    if "cuda" not in manifests:
        raise RuntimeError("Missing reference histories")
    for label, rows, dual in inputs():
        ready = {
            name: (cache / name / (label + ".npy"))
            for name in manifests
            if (cache / name / (label + ".npy")).exists()
            and "history_sha256" in manifests[name]["calls"].get(label, {})
        }
        if not ready:
            continue
        x = jnp.asarray(rows)
        (z, dz, dp), bg = measured(solver.background, x[:, :6], dual)
        physical, encode_s = measured(encode, z, dz)
        with np.load(cache / "packed" / (label + ".npz")) as f:
            np.testing.assert_array_equal(rows, f["rows"])
            for key, packed in zip(FIELDS, physical, strict=True):
                np.testing.assert_allclose(np.asarray(packed), f[key], rtol=1.0e-12, atol=1.0e-12)
        if dual not in project:
            project[dual] = projector(solver.model.SS, dual)
        section = report["calls"][label] = {"background_s": bg, "encode_s": encode_s, "methods": {}}
        for name, path in ready.items():
            raw = np.load(path, allow_pickle=False)
            info = manifests[name]
            if info["device"] != report["device"] or info["wave_sha256"] != digest(
                solver.model.PE.k_axis_perturbations
            ):
                raise ValueError("Inconsistent physical grid or GPU")
            if digest(raw) != info["calls"][label]["history_sha256"]:
                raise ValueError("Unexpected scratch data")
            h = jax.device_put(raw)
            warm = 2 if not label.startswith("fd_") else 0
            (pt, dpt), read = timed(decode, (h, physical[-1], z, dz), warm)
            (c, jac), elapsed = timed(
                project[dual], (solver.table, z, dz, dp, pt, dpt, solver.angular), warm
            )
            values = {"rows": rows, "c": c}
            if dual:
                (parts, gx, gc), score_t = timed(force, (x, c), warm)
                grad, dot_t = timed(pullback, (gx, gc, jac), warm)
                values.update(grad=grad, jac=jac, gc=gc, gx=gx)
                score_t["pullback"] = dot_t
            else:
                parts, score_t = timed(score, (x, c), warm)
            if c.devices() != {solver.gpu} or c.shape != (2, 4, 2509) or parts.shape != (2, 4):
                raise ValueError("Invalid score or spectral layout")
            save(out, f"{name}_{label}", parts=parts, **values)
            section["methods"][name] = {"decode": read, "projection": elapsed, "score": score_t}
            print("Score", label, name, np.asarray(parts)[:, :3].sum(1), flush=True)
            snapshot(out, report)
            del raw, h, pt, dpt, c, jac, values
        del physical, z, dz, dp
    report.update(end=time.time())
    snapshot(out, report)
    from .rsa import score_controls

    score_controls(cache, out, manifests, solver, encode, project[False], score, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    run(args.out, args.cache, args.data, args.names)
