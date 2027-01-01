"""Separate launch geometry, grid refinement and CLASS discrepancies on retained skies."""

import argparse
import json
from pathlib import Path

import numpy as np
from forward.class_anchor import TIGHT
from reference.compare_resolution import class_run, meta, rows
from reference.cost import telemetry
from reference.paired_endpoints import contrast
from reference.samples import NAMES, read_json

from .endpoint_batch import checked_result
from .measure import digest
from .paired import add_bands


def widths(measurements):
    if len(measurements) != 6:
        raise ValueError("Expected six matched width calls")
    for i, d in enumerate(measurements):
        order = ["wide", "two"]
        if d["order"] != (order[::-1] if i % 2 else order) or d["attempts"] <= 0:
            raise ValueError("Unmatched widths or missing adaptive attempts")
    costs = np.array([[d["seconds"][n] for n in ("wide", "two")] for d in measurements])
    if not np.all(np.isfinite(costs)) or np.any(costs <= 0):
        raise ArithmeticError("Unexpected time")
    ratio = costs[:, 1] / costs[:, 0]
    return dict(
        wide_s=costs[:, 0].tolist(),
        two_s=costs[:, 1].tolist(),
        median_s=np.median(costs, axis=0).tolist(),
        paired_ratio=float(np.median(ratio)),
        paired_range=[float(ratio.min()), float(ratio.max())],
        changed_counters=sum(d["changed_counters"] for d in measurements),
        max_abs_history=max(d["max_history_error"] for d in measurements),
    )


def load_run(folder, log, name, x, recorded, *, skip=6, modes=200):
    result = []
    timing = []
    for i, y in enumerate(x):
        cost = log["calls"][str(i)][name]
        with np.load(folder / f"{name}_{i:03d}.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(y, f["rows"])
            np.testing.assert_array_equal(f["recorded"], recorded[i])
            data = {k: f[k] for k in ("stats", "parts", "c")}
        delta = checked_result(data, recorded[i], modes=modes)
        np.testing.assert_array_equal(delta, cost["component_max"])
        for field, j in (("trials", 1), ("rejected", 2)):
            if cost[field] != int(data["stats"][..., j].sum()):
                raise ValueError("Incomplete adaptive counters")
        result.append(data)
        timing.append([cost[k] for k in ("ode_s", "project_score_s", "trials", "rejected")])
    a = np.array(timing)
    if not 0 <= skip < len(a):
        raise ValueError("No timed repetitions")
    w = a[skip:]
    if not np.all(np.isfinite(a)) or np.any(a[:, :3] <= 0):
        raise ArithmeticError("Bad time or attempts")
    return (
        np.stack([r["c"] for r in result]),
        np.stack([r["parts"][:, :3] for r in result]),
        dict(
            ode_s=float(np.mean(w[:, 0])),
            projection_with_score_s=float(np.mean(w[:, 1])),
            first_ode_s=float(a[0, 0]),
            first_projection_s=float(a[0, 1]),
            trials=int(a[:, 2].sum()),
            rejected=int(a[:, 3].sum()),
            warm_calls=len(w),
        ),
    )


def report(out, control, tight, bands_data=None):
    folder = out / "endpoints"
    log = read_json(folder / "summary.json")
    base = meta(control)
    ids = np.arange(129, 506, 8)
    x, c, f, a, d, parent = rows(control, ids, ("x", "c", "cobaya", "sky", "abcmb"))
    if (
        log["stream_sha256"] != base["stream_sha256"]
        or log["input_sha256"] != digest(x)
        or log["names"] != NAMES
        or log["batch"] != 16
        or log["completed"] != len(ids)
        or log["lens_reconstruction"]
        or not log["atomic_rates"]
        or log["options"]["nominal"]["tighten"] != 1.0
        or log["options"]["refined"]["tighten"] != 0.04
        or log["double_build"]["kernel"]["max_step"] != 0.03
        or log["refinement"]["max_step"] != 0.0075
    ):
        raise ValueError("Incomplete or incompatible physical run")
    np.testing.assert_array_equal(ids, log["rounds"])
    sky = dict(retained=a)
    terms = dict(retained=np.zeros_like(d[..., :3]))
    costs = {}
    for name in ("nominal", "refined"):
        sky[name], values, costs[name] = load_run(folder, log, name, x, d)
        terms[name] = values - d[..., :3]
    sky["tight"], v, worker = class_run(tight, "tight", TIGHT, base, ids, parent, x, f[..., 3])
    terms["tight"] = v - d[..., :3]
    diffs = (
        ("retained", "nominal"),
        ("nominal", "refined"),
        ("retained", "refined"),
        ("refined", "tight"),
        ("retained", "tight"),
    )
    stats = {u + "_to_" + v: contrast(x, terms[u], terms[v], NAMES) for u, v in diffs}
    for name in NAMES:

        def shift(k):
            return stats[k]["parameters"][name]["shift_in_sd"]

        total = sum(
            shift(k) for k in ("retained_to_nominal", "nominal_to_refined", "refined_to_tight")
        )
        np.testing.assert_allclose(shift("retained_to_tight"), total, atol=1e-10, rtol=0)
    if bands_data:
        subset = {k: stats[k] for k in ("nominal_to_refined", "refined_to_tight")}
        add_bands(bands_data, NAMES, ids, x, sky, terms, subset)
    trace = telemetry(out / "gpu_samples.csv")
    selected = trace[(trace[:, 0] >= log["start"]) & (trace[:, 0] <= log["end"])]
    return dict(
        stream_sha256=log["stream_sha256"],
        input_sha256=digest(x),
        device=log["device"],
        jax=log["jax"],
        positions=int(x.shape[0] * x.shape[1]),
        peak_MiB=float(selected[:, 1].max()),
        wall_s=log["end"] - log["start"],
        queue_s=log["queue"]["wall_s"],
        widths=widths(log["widths"]),
        typed_options=log["options"],
        costs=costs,
        class_control=worker,
        comparisons=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "control", "tight", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--bands-data", type=Path)
    a = p.parse_args()
    result = report(a.out, a.control, a.tight, a.bands_data)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, s in result["comparisons"].items():
        print(name, s["centered_rms"], s["changed_simall"], s["parameters"]["h"]["shift_in_sd"])
