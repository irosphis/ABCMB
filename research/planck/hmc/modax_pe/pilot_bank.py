"""Move one frozen physical Jacobian pilot out of the production worker.

This file contains arrays only. It is never used for an endpoint spectrum,
post-acceptance sky or Planck value. The consumer rebuilds the metric,
checks the stored score against the live likelihood and begins a new chain.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np


KEYS = ("rows", "c", "jac", "parts", "grad")
IDENTITY = (
    "chains",
    "names",
    "center",
    "scales",
    "components",
    "pilot",
    "lowE_force",
    "endpoint_lowE",
    "atomic_rates",
    "clock",
    "lens_reconstruction",
    "amplitude",
)


def check_arrays(data):
    shapes = {
        "rows": (16, 27),
        "c": (16, 4, 2509),
        "jac": (6, 16, 4, 2509),
        "parts": (16, 4),
        "grad": (16, 27),
    }
    if set(data) != set(shapes):
        raise ValueError("Unexpected pilot fields")
    for k, shape in shapes.items():
        a = data[k]
        if a.dtype != np.float64 or a.shape != shape or not np.all(np.isfinite(a)):
            raise ValueError("Invalid pilot " + k)
    if np.any(np.max(abs(data["jac"]), axis=(2, 3)) == 0):
        raise ValueError("Missing physical columns")


def pack(directory, file):
    """Extract the physical derivative rows without saving runtime state."""
    s = json.loads((directory / "summary.json").read_text())
    if (
        s["integrator"] != "split"
        or s["chains"] != 16
        or s["diagnostic_precision"]
        or s.get("pilot_bank") is not None
        or s["optics"] != "shared"
        or not s["atomic_rates"]
        or s["lens_reconstruction"]
        or s["completed"] < s["block"]
        or s.get("pilot_ode_directions", 4) != 4
        or not s["saha_panels"]
    ):
        raise ValueError("Supply a fresh physical split pilot with a completed first block")
    parts = []
    for i in range(0, 16, 4):
        with np.load(directory / f"columns_{i:02d}.npz", allow_pickle=False) as f:
            parts.append({k: f[k] for k in KEYS})
    data = {k: np.concatenate([x[k] for x in parts], axis=1 if k == "jac" else 0) for k in KEYS}
    check_arrays(data)
    with np.load(directory / "metric.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["x"], data["rows"])
    meta = dict(
        version=1,
        identity={k: s[k] for k in IDENTITY},
        source={
            k: s[k]
            for k in (
                "kernel",
                "wave_sha256",
                "force_options",
                "force_projection",
                "optics",
                "saha_panels",
                "force_cell_order",
                "delayed_tau",
                "packages",
                "jax",
            )
            if k in s
        },
        initial_joint_s=s["initial_joint"]["first_s"],
    )
    body = json.dumps(meta, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    with file.open("xb") as stream:
        np.savez_compressed(stream, meta=np.frombuffer(body, dtype=np.uint8), **data)
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file, sha256, report, rows):
    """Pin the content, independent pilot coordinates, targets and priors."""
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Pilot bank SHA-256 mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        if set(f.files) != {"meta", *KEYS} or f["meta"].dtype != np.uint8:
            raise ValueError("Malformed bank")
        meta = json.loads(f["meta"].tobytes())
        arrays = {k: f[k] for k in KEYS}
    if meta.get("version") != 1 or meta.get("identity") != {k: report[k] for k in IDENTITY}:
        raise ValueError("Pilot positions or inference settings changed")
    check_arrays(arrays)
    np.testing.assert_allclose(arrays["rows"], rows, atol=1e-12, rtol=1e-12)
    return arrays, dict(
        sha256=sha256, source=meta["source"], original_joint_s=meta["initial_joint_s"]
    )


def for_population(file, sha256, report, rows, positions, encode):
    """Validate the original pilot recipe independently of the production population.

    The frozen columns cover the first 16 distinct starts. For the wider
    population recompute the *source* recipe from the pinned positions.
    The new covariance and the new mean exclude all live starting points.
    """
    from .pilot_metric import pilot

    size = report["chains"]
    if size not in (16, 32, 64) or rows.shape != (size, 27):
        raise ValueError("Expected 16, 32 or 64 independent physical starting points")
    if size == 16:
        return read(file, sha256, report, rows)
    source_rows, _, _, recipe = pilot(positions, encode, report["names"], 16)
    live_rows, _, _, live = pilot(positions, encode, report["names"], size)
    if live != report["pilot"] or recipe["positions_sha256"] != live["positions_sha256"]:
        raise ValueError("Inconsistent population or pilot position provenance")
    np.testing.assert_allclose(live_rows, rows, atol=1e-12, rtol=1e-12)
    source = dict(report, chains=len(source_rows), pilot=recipe)
    arrays, meta = read(file, sha256, source, rows[:16])
    return arrays, dict(meta, source_pilot=recipe, production_chains=size)


def check_scores(data, parts, grad, scales):
    """Use the current Planck and prior functions, including the original lowE table."""
    np.testing.assert_allclose(parts, data["parts"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        np.asarray(grad) * scales, data["grad"] * scales, atol=1e-7, rtol=1e-8
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    print(pack(args.directory, args.file))
