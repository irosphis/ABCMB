"""Paired numerical and timing effects of each perturbation precision decision."""

import argparse
import json
from pathlib import Path

import numpy as np
from forward.class_anchor import TIGHT
from reference.compare_resolution import class_run, meta, rows
from reference.cost import telemetry
from reference.paired_endpoints import contrast
from reference.samples import NAMES, read_json

from .common_endpoints import FIDUCIAL
from .common_report import spectra
from .endpoint_resolution import load_run
from .measure import digest
from .phase_precision import CONFIGS, balanced_order, policy


def decomposition(values):
    """Finite differences about the all-double solver, including all interactions."""
    parts = {}
    for code in CONFIGS:
        # Product order visits every subset before its supersets.
        parts[code] = np.array(values[code], dtype=float, copy=True)
        for mask, item in parts.items():
            if mask != code and all(a == "d" or b == "s" for a, b in zip(mask, code, strict=True)):
                parts[code] -= item
    np.testing.assert_allclose(sum(parts.values()), values["sss"], rtol=2e-12, atol=2e-12)
    return parts


def audit(log):
    sequence = [log["calls"][str(i)] for i in range(len(log["calls"]))]
    if len(sequence) < 16 or len(sequence) % 8:
        raise ValueError("Need one startup cycle and complete balanced repetitions")
    for i, row in enumerate(sequence):
        if tuple(row["order"]) != balanced_order(i):
            raise ValueError("Unexpected order across precision regimes")
        for name in CONFIGS:
            r = row[name]
            for key in ("trials", "rejected"):
                counts = r["phase_" + key]
                if len(counts) != 4 or min(counts) < 0 or sum(counts) != r[key]:
                    raise ValueError("Inconsistent attempts by integration interval")
    return sequence[8:]


def estimate(x, a, b):
    check = contrast(x[..., :6], a, b, NAMES[:6])
    largest = max(check["parameters"], key=lambda k: abs(check["parameters"][k]["shift_in_sd"]))
    check["largest_coordinate"] = largest
    return check


def report(out, control, tight, grid):
    folder = out / "regimes"
    log = read_json(folder / "summary.json")
    base = meta(control)
    ids = np.arange(129, 506, 8)
    x, ref, old, d, parent = rows(control, ids, ("x", "cobaya", "sky", "abcmb"))
    cfg = log["common"]
    if (
        log["name"] != "phase-precision"
        or log["stream_sha256"] != base["stream_sha256"]
        or log["input_sha256"] != digest(x)
        or log["names"] != NAMES
        or log["batch"] != 16
        or log["completed"] != len(ids)
        or len(log["calls"]) != len(ids)
        or log["lens_reconstruction"]
        or not log["atomic_rates"]
        or log["options"]["nominal"]["tighten"] != 1.0
        or log["refinement"]["max_step"] != 0.03
        or cfg["storage"] != "float32"
        or cfg["schedule"]["radials"] != 3
        or cfg["table_bytes"] * 2 != cfg["master_table_bytes"]
        or cfg["method"] != "combined"
        or tuple(log["fiducial"]) != FIDUCIAL
        or log["precision_by_system"] != {c: policy(c) for c in CONFIGS}
    ):
        raise ValueError("Unmatched experiment")
    np.testing.assert_array_equal(ids, log["rounds"])
    with np.load(folder / "reference.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["rows"], FIDUCIAL)
        if digest((f["chi"], f["measure"])) != log["reference_sha256"]:
            raise ValueError("Changed common-grid reference")
    warm = audit(log)
    grids = grid / "common"
    saved = read_json(grids / "summary.json")
    for key in ("device", "reference_sha256", "input_sha256", "wave_sha256", "stream_sha256"):
        if saved[key] != log[key]:
            raise ValueError(f"Incompatible physical reference at {key}")
    before, old_score, _ = load_run(grids, saved, "storage32", x, d)
    class_sky, v, _ = class_run(tight, "tight", TIGHT, base, ids, parent, x, ref[..., 3])
    tight_terms = v - d[..., :3]
    times = {}
    scores = {}
    results = {}
    for name in CONFIGS:
        sky, parts, costs = load_run(folder, log, name, x, d, skip=8)
        scores[name] = parts - d[..., :3]
        if name == "ddd":
            anchor = sky
            alignment = dict(
                loglike=estimate(x, old_score - d[..., :3], scores[name]),
                spectra=spectra(before, anchor),
                retained_spectra=spectra(old, anchor),
                tight_spectra=spectra(anchor, class_sky),
            )
        times[name] = np.array([row[name]["ode_s"] for row in warm])
        combined = np.array([row[name]["ode_s"] + row[name]["project_score_s"] for row in warm])
        baseline = np.array([row["ddd"]["ode_s"] + row["ddd"]["project_score_s"] for row in warm])
        results[name] = dict(
            costs=costs,
            phase_attempts=np.sum([r[name]["phase_trials"] for r in warm], axis=0).tolist(),
            paired_ode_ratio=float(np.median(times["ddd"] / times[name])),
            mean_ode_and_sky=float(combined.mean()),
            paired_total_ratio=float(np.median(baseline / combined)),
            vs_double=estimate(x, scores["ddd"], scores[name]),
            vs_retained=estimate(x, np.zeros_like(scores[name]), scores[name]),
            to_tight=estimate(x, scores[name], tight_terms),
            spectra=spectra(anchor, sky),
        )
    terms = decomposition({k: v.sum(-1) for k, v in scores.items()})
    seconds = decomposition(times)
    effects = {
        k: dict(
            seconds=float(seconds[k].mean()),
            centered_rms=float(terms[k].std()),
            max_abs=float(np.max(np.abs(terms[k]))),
        )
        for k in CONFIGS[1:]
    }
    trace = telemetry(out / "gpu_samples.csv")
    board = trace[(trace[:, 0] >= log["start"]) & (trace[:, 0] <= log["end"])]
    return dict(
        device=log["device"],
        jax=log["jax"],
        reference_sha256=log["reference_sha256"],
        input_sha256=log["input_sha256"],
        stream_sha256=log["stream_sha256"],
        positions=len(x) * x.shape[1],
        common=cfg,
        phase_precision=log["precision_by_system"],
        peak_MiB=float(board[:, 1].max()),
        wall_s=log["end"] - log["start"],
        queue_s=log["queue"]["wall_s"],
        alignment=alignment,
        results=results,
        effects=effects,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "control", "tight", "grid", "destination"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    data = report(args.out, args.control, args.tight, args.grid)
    args.destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for name, r in data["results"].items():
        s = r["vs_double"]
        k = s["largest_coordinate"]
        print(
            name,
            r["costs"]["ode_s"],
            r["mean_ode_and_sky"],
            s["centered_rms"],
            s["changed_simall"],
            k,
            s["parameters"][k]["shift_in_sd"],
        )
