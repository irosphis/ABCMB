"""Check the physical grid and independent rescoring of a four-way angular replay."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


METHODS = ("separate32", "time224", "residual", "window")
PARAMETERS = ("omega_b", "omega_c", "h", "tau", "ln1e10As", "ns")
SCORES = (
    "planck_2018_highl_plik.TTTEEE",
    "planck_2018_lowl.TT_clik",
    "planck_2018_lowl.EE_clik",
    "prior",
)


def read(path):
    return json.loads(path.read_text())


def grid_change(old, current, logs):
    """Check both grid digests before measuring drift in the shared reference."""
    if any(
        logs[0][k] != logs[1][k]
        for k in ("wave_sha256", "stream_sha256", "input_sha256", "fiducial")
    ):
        raise ValueError("The two thermal calculations have different inputs")
    changes = {}
    with np.load(old / "reference.npz") as x, np.load(current / "reference.npz") as y:
        if not np.array_equal(x["rows"], y["rows"]):
            raise ValueError("Reference cosmology changed")
        for saved, log in zip((x, y), logs, strict=True):
            raw = np.ascontiguousarray((saved["chi"], saved["measure"]))
            if hashlib.sha256(raw.tobytes()).hexdigest() != log["reference_sha256"]:
                raise ValueError("Reference grid digest mismatch")
        for key in ("chi", "measure"):
            if x[key].shape != y[key].shape:
                raise ValueError("Reference grid shape changed")
            err = y[key] - x[key]
            changes[key] = dict(
                max_abs=float(abs(err).max()),
                relative_l2=float(np.linalg.norm(err) / np.linalg.norm(x[key])),
            )
    return dict(changes, hashes=[d["reference_sha256"] for d in logs])


def crosscheck(cpu, n, width, methods=METHODS):
    expected = {f"regimes/{k}_{i:03d}.npz" for k in methods for i in range(n)}
    if (
        tuple(cpu["components"]) != SCORES
        or cpu["count"] != len(expected) * width
        or set(cpu["files"]) != expected
        or any(row["n"] != width for row in cpu["files"].values())
    ):
        raise ValueError("Missing CPU reference inputs")
    errors = np.asarray([row["max_abs"] for row in cpu["files"].values()])
    if (
        errors.shape != (len(expected), len(SCORES))
        or not np.all((errors >= 0) & (errors < 1.0e-8))
        or not np.array_equal(errors.max(0), cpu["max_abs"])
    ):
        raise ValueError("Failed component check")
    return {"count": cpu["count"], "max_abs": cpu["max_abs"]}


def record(old, current, stats, cpu, revision):
    logs = [read(root / "summary.json") for root in (old, current)]
    log = logs[1]
    n, width = log["completed"], log["batch"]
    if (
        not re.fullmatch("[0-9a-f]{40}", revision)
        or (n, width) != (72, 16)
        or stats["positions"] != n * width
        or any(
            log[k] != stats[k]
            for k in ("device", "jax", "stream_sha256", "input_sha256", "endpoint_thermal")
        )
        or log["lens_reconstruction"]
        or set(stats["costs"]) != set(METHODS)
        or stats.get("conditional_disco") is not None
    ):
        raise ValueError("Different methods, platform or input population")
    report = {
        k: stats[k]
        for k in (
            "stream_sha256",
            "input_sha256",
            "device",
            "jax",
            "positions",
            "peak_MiB",
            "wall_s",
            "queue_s",
            "class_control",
            "costs",
            "angular_timing",
            "spectra",
        )
    }
    report["components"] = crosscheck(cpu, n, width)
    report["code"] = revision
    report["grid"] = {
        k: stats["table"][k]
        for k in (
            "quintic_sha256",
            "schedule",
            "residual_methods",
            "method",
            "residual_fraction",
            "angular_bytes",
            "angular_weights_sha256",
            "projected",
            "table_bytes",
            "storage",
        )
    }
    report["comparisons"] = {}
    for cost in stats["costs"].values():
        if (
            cost["warm_calls"] != 60
            or cost["policy"] != "sss"
            or cost["ode_s"] != stats["costs"]["separate32"]["ode_s"]
            or not np.isclose(
                cost["ode_s"] + cost["projection_with_score_s"],
                cost["total_s"],
                rtol=1.0e-12,
                atol=0.0,
            )
        ):
            raise ValueError("Unmatched evolution or incomplete timing")
    for tag, item in stats["comparisons"].items():
        row = {k: v for k, v in item.items() if k != "parameters"}
        params = item["parameters"]
        if len(params) != 27:
            raise ValueError("Missing a physical shift estimate")
        row["cosmology_shift_in_sd"] = {key: params[key]["shift_in_sd"] for key in PARAMETERS}
        if tag in ("time224_to_tight", "time224_to_window", "separate32_to_time224"):
            row["parameters"] = params
        report["comparisons"][tag] = row
    report["thermal"] = stats["endpoint_thermal"]
    report["old_and_new_grid"] = grid_change(old, current, logs)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("previous_regimes", "regimes", "comparison", "cobaya", "revision", "output"):
        parser.add_argument(field, type=Path)
    a = parser.parse_args()
    result = record(
        a.previous_regimes,
        a.regimes,
        read(a.comparison),
        read(a.cobaya),
        a.revision.read_text().strip(),
    )
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
