"""Verify the independent time grids with a common projector and Planck score."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from target import build_target

from modax_pe.bands import high_ell
from score import make_force, pullback


def collect(folder, control, data):
    meta = json.loads((folder / "summary.json").read_text())
    spec = json.loads((Path(__file__).resolve().parents[2] / "nuisance.json").read_text())
    names, _, scale, score, _ = build_target(data, spec)
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("Select CPU and enable double precision for the offline score")
    force = make_force(score)
    scale = np.asarray(scale)
    n = 5
    records = {}
    out = {
        "device": meta["device"],
        "setup_s": meta["setup_s"],
        "peak_MiB": meta["peak_MiB"],
        "parameters": names,
        "scale": scale.tolist(),
        "methods": {},
        "deltas": {},
    }

    def evaluate(x, c, jac=None):
        p, gx, gc = force(x, c)
        result = {"parts": np.asarray(p), "rows": x, "c": c, "gc": np.asarray(gc)}
        if jac is not None:
            result.update(jac=jac, grad=np.asarray(pullback(gx, gc, jac)) * scale)
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ArithmeticError("Nonfinite score or derivative")
        return result

    def join(rows):
        return {k: np.concatenate([v[k] for v in rows], axis=int(k == "jac")) for k in rows[0]}

    points = []
    for i in range(2 * n):
        with np.load(control / f"point_{i}.npz") as f:
            points.append(dict(f))
    truth = []
    for i in range(n):
        x, c, old = (
            np.stack([r[k] for r in points[2 * i : 2 * i + 2]]) for k in ("x", "c", "parts")
        )
        got = evaluate(x, c)
        np.testing.assert_allclose(got["parts"][:, :3], old[:, :3], rtol=0.0, atol=2.0e-7)
        truth.append(got)
    records["CLASS"] = join(truth)

    for method in meta["methods"]:
        info = out["methods"][method] = {}
        for mode in ("primal", "dual"):
            batches = meta["passes"][mode]["batches"]
            if len(batches) != n:
                raise ValueError(f"Expected {n} complete two-row batches")
            rows = []
            for i in range(n):
                with np.load(folder / f"{method}_{mode}_{i}.npz") as f:
                    x, c, s = f["x"], f["c"], f["status"]
                    if s.shape != (2, 200, 4) or np.any(s[..., 0]) or np.any(s[..., 3] != 500):
                        raise ArithmeticError("Invalid perturbation history")
                    np.testing.assert_array_equal(x, truth[i]["rows"])
                    rows.append(evaluate(x, c, f["jac"] if mode == "dual" else None))
            data_rows = join(rows)
            stats = [v["methods"][method] for v in batches]
            times = [t["kernel_s"] for t in stats]
            info[mode] = {
                "first_s": times[0],
                "warm_s": times[1:],
                "median_s": float(np.median(times[1:])),
                "attempts": [t["trials"] for t in stats],
                "rejects": [t["rejects"] for t in stats],
            }
            if mode == "primal":
                records[method] = data_rows
            else:
                # Keep the endpoint spectra distinct from joint value-and-gradient spectra.
                records[method + "_dual"] = data_rows
                val = records[method]["parts"][:, :3]
                info["joint_value_minus_primal"] = (
                    (data_rows["parts"][:, :3] - val).sum(-1).tolist()
                )
        info["ratio"] = info["dual"]["median_s"] / info["primal"]["median_s"]
        print(method, info["primal"]["median_s"], info["dual"]["median_s"], flush=True)

    def contrast(a, b):
        left, right = records[a], records[b]
        details = high_ell(left, right, scale)
        tt = details["bands"]["TT_1000_1499"]
        diff = right["parts"][:, :3] - left["parts"][:, :3]
        change = diff.sum(-1)
        r = {
            "delta_loglike": change.tolist(),
            "centered_rms": float(np.std(change)),
            "max_abs": float(abs(change).max()),
            "max_plik_closure": details["max_closure"],
            "max_abs_components": np.max(abs(diff), axis=0).tolist(),
            "TT_1000_1499": tt,
        }
        if "grad" in left and "grad" in right:
            df = right["grad"] - left["grad"]
            r.update(
                force_rms=np.sqrt(np.mean(df**2, axis=0)).tolist(),
                max_abs_force=np.max(abs(df), axis=0).tolist(),
            )
        out["deltas"][f"{a}_to_{b}"] = r

    for k in meta["methods"]:
        contrast(k, "CLASS")
        for ref in ("kvaerno5_x4", "rodas5p_x4", "baseline"):
            if k != ref:
                contrast(k, ref)
                contrast(k + "_dual", ref + "_dual")
    contrast("combined_local", "combined_phase")
    contrast("combined_local_dual", "combined_phase_dual")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report = collect(args.folder, args.control, args.data)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
