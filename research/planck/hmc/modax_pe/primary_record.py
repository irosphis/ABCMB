"""Join an audited value replay, the CPU wrapper check and synchronized cost accounting."""

import argparse
import json
from pathlib import Path
import re

import numpy as np


def record(comparison, checked, log, revision):
    d = dict(comparison)
    names = {"moving", "quintic", "early64", "single", "corrected", "offset", "batch"}
    n = log["completed"]
    width = log["batch"]
    expected = {f"regimes/{k}_{i:03d}.npz" for k in names for i in range(n)}
    expected.update(f"disco/value_{i:03d}.npz" for i in range(n))
    if (
        not re.fullmatch("[0-9a-f]{40}", revision)
        or (n, width) != (72, 16)
        or d["positions"] != n * width
        or checked["count"] != len(expected) * width
        or set(checked["files"]) != expected
        or any(row["n"] != width for row in checked["files"].values())
        or set(d["costs"]) != names | {"disco"}
        or any(c["warm_calls"] != 60 for c in d["costs"].values())
        or any(d[k] != log[k] for k in ("input_sha256", "stream_sha256", "device", "jax"))
    ):
        raise ValueError("Inconsistent report or incomplete CPU coverage")
    errors = np.array([v["max_abs"] for v in checked["files"].values()])
    if errors.shape != (len(expected), 4) or not np.all(
        np.isfinite(errors) & (errors >= 0) & (errors < 1.0e-8)
    ):
        raise ValueError("Failed component check")
    d["warm_host_s"] = {
        k: float(np.median([r[k] for r in log["queue"]["records"][-60:]]))
        for k in ("host_s", "wait_s")
    }
    d["batch"] = width
    d["evolution"] = dict(
        abcmb_modes=200,
        abcmb_times=500,
        disco_modes=d["conditional_disco"]["modes"],
        disco_times=d["conditional_disco"]["times"],
    )
    disco = d["costs"]["disco"]
    d["conditional_gap"] = {
        k: dict(
            evolution_s=t["ode_s"] - disco["ode_s"],
            projection_with_score_s=t["projection_with_score_s"] - disco["projection_with_score_s"],
            total_s=t["total_s"] - disco["total_s"],
            ratio=t["total_s"] / disco["total_s"],
        )
        for k, t in d["costs"].items()
        if k != "disco"
    }
    for v in d["conditional_gap"].values():
        np.testing.assert_allclose(
            v["evolution_s"] + v["projection_with_score_s"], v["total_s"], rtol=0, atol=1.0e-12
        )
    d["revision"] = revision
    d["cpu_sky_check"] = dict(count=checked["count"], max_abs=errors.max(axis=0).tolist())
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("comparison", "cobaya", "regimes_log", "revision", "output"):
        parser.add_argument(field, type=Path)
    a = parser.parse_args()
    measured = record(
        *(json.loads(f.read_text()) for f in (a.comparison, a.cobaya, a.regimes_log)),
        a.revision.read_text().strip(),
    )
    a.output.write_text(json.dumps(measured, indent=2, allow_nan=False) + "\n")
