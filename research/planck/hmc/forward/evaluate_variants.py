"""Score common T4 inputs on a CPU, including finite differences and a CLASS control."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from common import fixture
from difference import checks
from score import make_force, pullback
from target import build_target

HERE = Path(__file__).resolve().parent
ELL = np.arange(2509)
WEIGHT = ELL*(ELL+1)/(2.*np.pi)


def evaluate(source, data, control=None):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("Use CPU and FP64")
    summary = json.loads((source/"summary.json").read_text())
    evolution = "baseline" in summary["methods"]
    ref = "baseline" if evolution else "native"
    cases = list(summary["methods"])
    spec = json.loads((HERE.parents[1]/"nuisance.json").read_text())
    names, _, scale, score, _ = build_target(data, spec)
    force = make_force(score)
    result = dict(device=summary["device"], setup_s=summary["setup_s"],
                  peak_MiB=summary["peak_MiB"], physical_order=names,
                  channels=["TT", "EE", "BB", "TE"], scale=scale.tolist(),
                  parts=["Plik", "Commander", "SimAll", "prior"], reference=ref, passes={})
    values = {}
    for label in ("primal", "dual") if "dual" in summary["passes"] else ("primal",):
        run = summary["passes"][label]
        dual = label == "dual"
        batches = [t for t in run["batches"] if not t.get("name", "").startswith("fd_")]
        if len(batches) < 3:
            raise ValueError("A cold and at least two warm batches are required")
        out = result["passes"][label] = {}
        for key in cases:
            if evolution:
                elapsed = [b["methods"][key]["kernel_s"] for b in batches]
            else:
                elapsed = [b["times"][key] for b in batches]
            row = out[key] = dict(first_s=elapsed[0], warm_s=elapsed[1:],
                                  median_s=float(np.median(elapsed[1:])))
            if key == "ordered":
                # evolution.py checks full histories and statuses for equality.
                continue
            xyz, cls, parts, gradients = [], [], [], []
            for i in range(len(batches)):
                with np.load(source/f"{key}_{label}_{i}.npz") as bundle:
                    x, c = bundle["x"], bundle["c"]
                    if c.shape != (len(x), 4, 2509) or np.any(c[..., :2]):
                        raise ValueError("Unexpected C_ell convention")
                    if "status" in bundle:
                        s = bundle["status"]
                        if np.any(s[..., 0]) or np.any(s[..., 3] != summary["times"]):
                            raise ValueError("Failed solve")
                    if dual:
                        jac = bundle["jac"]
                        p, gx, gc = force(x, c)
                        g = np.asarray(pullback(gx, gc, jac))
                        gradients.append(g*scale)
                        if i == 0 and (source/f"{key}_fd_0_0.npz").exists():
                            def read(a, b):
                                with np.load(source/f"{key}_fd_{a}_{b}.npz") as fd:
                                    if np.any(fd["status"][..., 0]):
                                        raise ValueError("Failed difference solve")
                                    return fd["x"], fd["c"]
                            row["fd"] = checks(x, jac, c, g, values["primal", key][1][:len(x)],
                                               read, score, names, scale)
                    else:
                        p = score(x, c)
                    xyz.append(x)
                    cls.append(c)
                    parts.append(np.asarray(p))
            xv, cv, pv = map(np.concatenate, (xyz, cls, parts))
            gv = np.concatenate(gradients) if dual else None
            values[label, key] = xv, cv, pv, gv
            if dual:
                xx, cc, _, _ = values["primal", key]
                np.testing.assert_array_equal(xv, xx)
                row["primal_delta_Dl"] = float(np.max(np.abs((cv-cc)*WEIGHT)))
        x0, c0, p0, g0 = values[label, ref]
        controls = None
        if control is not None:
            np.testing.assert_allclose(x0, fixture().reshape(-1, 27), atol=1.e-12, rtol=0.)
            parts = []
            for i, x in enumerate(x0):
                with np.load(control/f"point_{i}.npz") as item:
                    np.testing.assert_allclose(x, item["x"], atol=1.e-12, rtol=0.)
                    parts.append(item["parts"][:3].sum())
            controls = np.asarray(parts)
        for key in cases:
            if key == "ordered":
                continue
            x, c, p, g = values[label, key]
            np.testing.assert_array_equal(x, x0)
            row = out[key]
            residual = (c-c0)*WEIGHT
            dp = (p-p0).sum(-1)
            row.update(max_abs_Dl=np.max(abs(residual), axis=(0, 2)).tolist(),
                       max_abs_parts=np.max(abs(p-p0), axis=0).tolist(),
                       delta_loglike=dp.tolist(), centered_rms=float(dp.std()))
            if dual:
                row.update(max_abs_force=np.max(abs(g-g0), axis=0).tolist(),
                           force_rms=float(np.sqrt(np.mean((g[:, :6]-g0[:, :6])**2))))
            if controls is not None:
                delta = p[:, :3].sum(-1)-controls
                row.update(versus_class=delta.tolist(), centered_class_rms=float(delta.std()))
            print(label, key, "median", round(row["median_s"], 5),
                  "max loglike shift", float(abs(dp).max()), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--control", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = evaluate(args.source, args.data, args.control)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
