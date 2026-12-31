"""Recompute foreground mean diagnostics from saved arrays with NumPy only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .mean_uncertainty import covariance_of_mean
else:
    from mean_uncertainty import covariance_of_mean


def load(folder, run):
    base = folder / "moments"
    rec = json.loads((base / f"{run}.json").read_text())
    with np.load(base / f"{run}.npz", allow_pickle=False) as d:
        raw, pool, exact = d["raw"], d["pool"], d["conditional"]
    source = "reference/class.npz" if run == "reference" else run + "/direct.npz"
    with np.load(folder / source, allow_pickle=False) as draws:
        np.testing.assert_array_equal(draws["x"][..., 9:], raw)
        if list(draws["names"][9:]) != rec["names"]:
            raise ValueError("Parameter order mismatch")
    if raw.shape != pool.shape or raw.shape[:2] != exact.shape[:2]:
        raise ValueError("Missing paired observations")
    if rec["draws"] != raw.shape[0] * raw.shape[1] or rec["chains"] != raw.shape[1]:
        raise ValueError("Missing moments")
    if not (
        rec["sky_count"] > 0
        and rec["max_sky_error"] < 1e-6
        and rec["max_error"] <= 1e-8
        and rec["min_runner_up"] >= 1e-7
    ):
        raise ValueError("Inconsistent sky or candidate diagnostics")
    if not (np.isfinite(raw).all() and np.isfinite(pool).all() and np.isfinite(exact).all()):
        raise ValueError("Non-finite moments")
    return rec, raw, pool, exact


def summaries(folder):
    runs = ("reference", "frame", "combined", "primary")
    source = {name: load(folder, name) for name in runs}
    for size in (16, 32, 48, 96):
        ref = {}
        for run, (rec, raw, pool, exact) in source.items():
            base = np.diag(covariance_of_mean(raw, size))
            for label, x, ids in (
                ("raw", raw, range(18)),
                ("analytic", exact, rec["columns"]),
                ("pool", pool, range(18)),
            ):
                avg = x.mean((0, 1))
                var = np.diag(covariance_of_mean(x, size))
                change = x - raw[..., list(ids)]
                paired = np.sqrt(np.diag(covariance_of_mean(change, size)))
                for j, k in enumerate(ids):
                    name = rec["names"][k]
                    key = label, name
                    if run == "reference":
                        ref[key] = avg[j], var[j]
                    m, v = ref[key]
                    yield dict(
                        run=run,
                        block=size,
                        method=label,
                        parameter=name,
                        mean=avg[j],
                        mcse=np.sqrt(var[j]),
                        raw_variance_ratio=base[k] / var[j],
                        change_from_raw=change[..., j].mean(),
                        paired_mcse=paired[j],
                        difference_from_class=avg[j] - m if run != "reference" else None,
                        pooled_mcse_units=(avg[j] - m) / np.sqrt(v + var[j])
                        if run != "reference"
                        else None,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(summaries(args.folder))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
