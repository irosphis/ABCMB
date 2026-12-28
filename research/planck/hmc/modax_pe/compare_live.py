"""Validate the four physical endpoints against the same inputs on one GPU."""

import argparse
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry

from .compare import completion, live, summary
from .diffrax_control import UPSTREAM
from .measure import SCALES, inputs

METHODS = ("upstream", "diffrax", "cuda", "modax")
SHARED = (
    "device",
    "jax",
    "packages",
    "parameters",
    "components",
    "projection",
    "scales",
    "wave_sha256",
)


def restart(root, samples, backend):
    """Compare a second process with access to the first process's caches."""
    folders = [root / (key + backend) for key in ("live", "reopen")]
    cold, warm = [json.loads((f / "summary.json").read_text()) for f in folders]
    for field in (*SHARED, "options", "backend", "kernel"):
        if cold.get(field) != warm.get(field):
            raise ValueError(f"Different {field} on restart")
    name = folders[1].name
    status = completion(root, name, warm)
    if (
        warm["name"] != name
        or not status["completed"]
        or status["exit_code"] != 0
        or warm["start"] < cold["end"]
        or warm["pid"] == cold["pid"]
    ):
        raise ValueError(f"Invalid restart {name}")
    result = {}
    for label, data in (("initial", cold), ("restart", warm)):
        result[label] = {
            "setup_s": data["setup_s"],
            "prepare_background_s": data["prepare_background_s"],
            "cache_start": data["cache_start"],
            "cache_end": data["cache_end"],
            "elapsed_s": data["end"] - data["start"],
            "calls": {
                key: summary(dict(call, evolution=call["total"]), samples)
                for key, call in data["calls"].items()
            },
        }
    delta = result["max_abs_change"] = {}
    for key in ("native_value", "native_dual"):
        path, other = (f / (key + ".npz") for f in folders)
        with np.load(path, allow_pickle=False) as a, np.load(other, allow_pickle=False) as b:
            if set(a.files) != set(b.files):
                raise ValueError("Changed outputs on restart")
            np.testing.assert_array_equal(a["rows"], b["rows"])
            delta[key] = {k: float(np.max(abs(a[k] - b[k]))) for k in a.files}
    return result


def audit(root):
    records = {}
    epochs = []
    expected = next(inputs())[1]
    for backend in METHODS:
        name = "live" + backend
        folder = root / name
        meta = json.loads((folder / "summary.json").read_text())
        if meta["name"] != name or meta["backend"] != backend:
            raise ValueError(f"Wrong backend in {folder}")
        status = completion(root, name, meta)
        if not status["completed"] or status["exit_code"] != 0:
            raise RuntimeError(f"Incomplete comparison for {name}")
        if set(meta["calls"]) != {"native_value", "native_dual"}:
            raise ValueError(f"Missing native control or extra clock in {folder}")
        if ("probe_s" in meta) != (backend == "upstream"):
            raise ValueError(f"Unexpected structural probe status in {name}")
        if backend in ("upstream", "diffrax"):
            method = "fixediter_kvaerno5" if backend == "upstream" else "kvaerno5"
            if meta["options"] != dict(source=UPSTREAM, chunk=100, method=method):
                raise ValueError(f"Wrong solver or mode chunk in {name}")
        elif backend == "modax":
            settings = meta["options"]
            if not (
                settings["drop_frozen"]
                and settings["max_directions_per_thread"] == 1
                and meta["kernel"]["max_step"] == 0.03
            ):
                raise ValueError("Expected the one-direction, reduced, step-limited solver")
        for key, call in meta["calls"].items():
            if len(call["total"]["warm_s"]) != 3:
                raise ValueError(f"Expected three synchronized warm calls for {name}/{key}")
            with np.load(folder / (key + ".npz"), allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], expected)
                np.testing.assert_array_equal(f["parts"], call["parts"])
                if f["c"].shape != (2, 4, 2509) or f["c"].dtype != np.float64:
                    raise ValueError("Expected two double precision lensed spectra")
                if key == "native_dual" and (
                    f["grad"].shape != (2, 27) or f["jac"].shape != (6, 2, 4, 2509)
                ):
                    raise ValueError(f"Incomplete derivative in {name}")
        shared = {k: meta[k] for k in SHARED}
        if records and shared != records["upstream"]:
            raise ValueError(f"Unmatched metadata in {name}")
        records[backend] = shared
        epochs.append((meta["start"], meta["end"]))
    intervals = sorted(epochs)
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("Expected sequential benchmark processes")
    np.testing.assert_array_equal(shared["scales"][:4], SCALES)
    samples = telemetry(root / "gpu_samples.csv")
    measured = live(root, samples, np.array(shared["scales"]), {})
    if len(measured["pairs"]) != 6:
        raise ValueError("Incomplete live comparison")
    restarts = {}
    if any(root.glob("reopen*/summary.json")):
        restarts = {method: restart(root, samples, method) for method in ("cuda", "modax")}
    return dict(
        **shared,
        restarts=restarts,
        batch=2,
        spectrum_order=["TT", "EE", "BB", "TE"],
        sky_units="D_l in microkelvin squared",
        lowE_in_force=False,
        telemetry_max_gap_s=float(np.diff(samples[:, 0]).max()),
        methods={},
        pairs={},
        live=measured,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.directory), indent=2, allow_nan=False) + "\n")
