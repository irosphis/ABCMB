"""Combine synchronized timings with the separate CPU variant evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(raw, scores):
    run = json.loads((raw/"summary.json").read_text())
    scored = json.loads(scores.read_text())
    if run["device"] != scored["device"] or run["setup_s"] != scored["setup_s"]:
        raise ValueError("Timing and scoring runs do not match")
    ode = "baseline" in run["methods"]
    report = {k: run[k] for k in ("device", "jax", "setup_s", "peak_MiB", "rate", "methods")}
    report.update(channels=scored["channels"], inputs=scored["physical_order"][:6],
                  scales=scored["scale"][:6], passes={})
    for name, step in run["passes"].items():
        batches = [t for t in step["batches"] if not t.get("name", "").startswith("fd_")]
        if len(batches) != 5:
            raise ValueError("Expected five pairs of positions")
        values = scored["passes"][name]
        out = report["passes"][name] = {"methods": {}}
        if "meter" in step:
            out["meter"] = step["meter"]
        if ode:
            out["storage_checks"] = [b.get("local") for b in batches]
        for key, row in values.items():
            times = [b["methods"][key]["kernel_s"] if ode else b["times"][key] for b in batches]
            np.testing.assert_array_equal(times, [row["first_s"], *row["warm_s"]])
            summary = out["methods"][key] = dict(first_s=times[0], warm_s=times[1:],
                                                  median_s=float(np.median(times[1:])))
            if key == "ordered":
                continue
            if ode:
                for field in ("trials", "rejects", "max_trials"):
                    summary[field] = [b["methods"][key][field] for b in batches]
            for field in ("max_abs_Dl", "max_abs_parts", "delta_loglike", "centered_rms",
                          "force_rms", "primal_delta_Dl", "centered_class_rms"):
                if field in row:
                    summary[field] = row[field]
            if "fd" in row:
                checks = row["fd"]["checks"]
                summary["differences"] = [
                    dict(step=step["step"], smooth_ad=case["smooth_ad"],
                         smooth_error=step["abs_smooth_force"], lowE_jump=step["lowE_jump"],
                         parameter=parameter)
                    for parameter, case in checks.items() for step in case["estimates"]
                ]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Directory from evolution.py or optics.py")
    parser.add_argument("scores", type=Path, help="Results of evaluate_variants.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.raw, args.scores)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
