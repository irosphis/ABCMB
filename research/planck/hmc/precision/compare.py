"""Measure spectral, likelihood and gradient drift at matched Planck inputs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage"))
from analyze import compare  # noqa: E402


def report(root):
    summary = json.loads((root / "summary.json").read_text())
    scale = np.asarray(summary.pop("scale"))
    for mode in ("fp64", "mixed", "fp32"):
        with np.load(root / (mode + ".npz"), allow_pickle=False) as f:
            actual = dict(f)
        assert all(np.isfinite(a).all() for a in actual.values())
        if mode == "fp64":
            baseline = actual
        row = compare(actual, baseline, scale)
        row["planck_components"] = actual["parts"][:, :3].tolist()
        row["peak_normalized_spectral_error"] = (
            np.max(abs(actual["c"] - baseline["c"]), axis=-1)
            / np.max(abs(baseline["c"]), axis=-1)
        ).max(axis=0).tolist()
        summary[mode] = row
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output.write_text(json.dumps(report(options.root), indent=2, allow_nan=False) + "\n")
