"""Audit the reusable projection against a native ABCMB spectral and force archive."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HMC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HMC / "stage"))
from analyze import compare, differences  # noqa: E402


def load(source):
    with np.load(source, allow_pickle=False) as f:
        values = {k: f[k] for k in ("x", "parts", "force", "c", "jac")}
    n = len(values["x"])
    assert values["c"].shape == (n, 4, 2509)
    assert values["jac"].shape == (6, n, 4, 2509)
    assert values["parts"].shape == (n, 4)
    assert values["x"].shape == values["force"].shape == (n, 27)
    assert all(np.isfinite(a).all() for a in values.values())
    return values


def assess(native, candidates):
    points = json.loads((HMC / "stage/points.json").read_text())
    scale = np.asarray(points["scale"])
    ref = load(native)
    np.testing.assert_array_equal(ref["x"], points["seed_x"])
    result = {}
    for path in candidates:
        values = load(path)
        np.testing.assert_array_equal(ref["x"], values["x"])
        row = compare(values, ref, scale)
        detail = differences(values, ref, scale)
        for field in ("components", "rel_l2_jacobian", "peak_normalized_spectra",
                      "count_lowE_changes", "max_scaled_force_per_parameter"):
            row[field] = detail[field]
        # Ratios to TE fail near sign changes. Normalize to the auto spectra.
        norm = abs(ref["c"][:, :, 2:]).copy()
        norm[:, 3] = np.sqrt(norm[:, 0] * norm[:, 1])
        assert (norm > 0.).all()
        diff = abs(values["c"][:, :, 2:] - ref["c"][:, :, 2:]) / norm
        row["max_normalized"] = diff.max(axis=-1).tolist()
        row["peak_ell"] = (2 + diff.argmax(axis=-1)).tolist()
        row["jacobian_per_point"] = (
            np.linalg.norm(values["jac"] - ref["jac"], axis=-1)
            / np.linalg.norm(ref["jac"], axis=-1)
        ).max(axis=(0, 2)).tolist()
        if path.stem in result:
            raise ValueError("Candidate stems must be unique")
        result[path.stem] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    metrics = assess(opts.reference, opts.candidates)
    opts.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
