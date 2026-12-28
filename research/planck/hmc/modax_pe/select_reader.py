"""Decide once between two double precision modax readers before initialization."""

import argparse
import json
from pathlib import Path

import numpy as np

from .paired import check_control, read


def select(a, x, b, y, *, expected=384):
    check_control(a, b)
    if b["name"] != "modax" or b["evolution"]["variant"] != "reduced":
        raise ValueError("Compare to the reduced late-time system")
    for field in (
        "names",
        "rounds",
        "input_sha256",
        "atomic_rates",
        "projection",
        "device",
        "batch",
    ):
        if a[field] != b[field]:
            raise ValueError("Mismatched " + field)
    for key in ("x", "recorded"):
        np.testing.assert_array_equal(x[key], y[key])
    if (
        np.unique(x["x"][..., :4].reshape(-1, 4), axis=0).shape[0] != expected
        or x["parts"].shape != y["parts"].shape
        or x["parts"].shape != (*x["x"].shape[:-1], 4)
        or x["parts"].size != 4 * expected
    ):
        raise ValueError("Expected a complete panel of distinct cosmologies")
    delta = y["parts"] - x["parts"]
    np.testing.assert_allclose(delta[..., 3], 0.0, rtol=0.0, atol=1.0e-10)
    ll = delta[..., :3].sum(-1)
    times = [np.median([s["total_s"] for s in u["series"][2:]]) for u in (a, b)]
    if not np.all(np.isfinite(times)) or min(times) <= 0 or not np.all(np.isfinite(ll)):
        raise ArithmeticError("Invalid paired measurements")
    changed = int((abs(delta[..., 2]) > 1.0e-9).sum())
    eligible = times[1] < times[0] and changed == 0 and np.max(abs(ll)) <= 1.0e-3
    return dict(
        selected="reduced" if eligible else "compact",
        controls=["compact", "reduced"],
        median_s=[float(v) for v in times],
        excluded_timing_batches=2,
        max_abs_loglike=float(abs(ll).max()),
        max_abs_component=np.max(abs(delta), axis=(0, 1)).tolist(),
        changed_lowE=changed,
        limit=1.0e-3,
        points=expected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    chosen = select(*read(args.root / "pairedmodax"), *read(args.root / "pairedreduced"))
    (args.root / "selection.json").write_text(json.dumps(chosen, allow_nan=False, indent=2) + "\n")
    print(chosen["selected"])
