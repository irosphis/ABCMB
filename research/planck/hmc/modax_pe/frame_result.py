"""Compare one-step motion forecasts with retained physical trajectories.

Use the same pilot-run variance when assessing both trajectories. These
statistics condition on one fitted population. They are not ESS estimates.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def mean_se(x):
    """Variation across chain averages conditional on shared warmup."""
    c = x.mean(0)
    return {"mean": float(c.mean()), "se": float(c.std(ddof=1) / np.sqrt(len(c)))}


def history(path):
    with np.load(path / "mean-inputs.npz") as data, np.load(path / "direct.npz") as draws:
        x, y = draws["x"][..., :6], data["trial"]
        prev = np.concatenate((data["start"][None], x[:-1]))
        a, accept = data["prob"], data["accepted"]
        if a.shape != x.shape[:2] or len(a) < 2 or x.shape[1] < 2:
            raise ValueError("A complete multi-chain history is required")
        if not np.isfinite(a).all() or not np.logical_and(0 <= a, a <= 1).all():
            raise ValueError("Invalid Metropolis probability")
        np.testing.assert_allclose(x, np.where(accept[..., None], y, prev), atol=1e-10, rtol=1e-12)
        return tuple(draws["names"][:6]), prev, y, x, a, accept


def jump_terms(start, trial, retained, prob, decision, variance):
    center = start.mean()
    x, y, z = [v - center for v in (start, trial, retained)]
    parts = np.array([x * y, x * (1 - prob) * (x - y), x * (decision - prob) * (y - x)])
    np.testing.assert_allclose(parts.sum(0), x * z, atol=1e-10, rtol=1e-10)
    scale = start.var()
    if min(variance, scale) <= 0:
        raise ValueError("Constant chain coordinate")
    lag = dict(zip(("proposal", "rejection", "draw"), (parts.mean(axis=(1, 2)) / scale).tolist()))
    return prob * (y - x) ** 2 / variance, {
        "realized_jump": mean_se((z - x) ** 2 / variance),
        "lag_product": float((x * z).mean() / scale),
        "lag_parts": lag,
    }


def evaluate(root):
    predictions = [read(root / name) for name in ("frame-combined.json", "frame-transfer.json")]
    base, fitted = [root / name for name in ("combined", "frame")]
    for field in ("stream_sha256", "frame_rounds", "proposals", "discard"):
        if predictions[0][field] != predictions[1][field]:
            raise ValueError(f"Unmatched forecast inputs at {field}")
    frozen = read(fitted / "performance.json")["warm_frame"]
    if predictions[1]["warmup_sha256"] != frozen["centered_sha256"]:
        raise ValueError("The transferred forecast must use the sampled frame")
    left, right = history(base), history(fitted)
    if (
        left[0] != right[0]
        or left[4].shape != right[4].shape
        or left[4].size != predictions[0]["proposals"]
    ):
        raise ValueError("Mismatched sample shapes or names")
    p = predictions[0]["frame_rounds"]
    if not p == frozen["rounds"] <= predictions[0]["discard"]:
        raise ValueError("The metric must freeze before retention")
    with np.load(base / "transitions.npz") as a, np.load(fitted / "transitions.npz") as b:
        early = {k: int(np.count_nonzero(a[k][:p] != b[k][:p])) for k in ("accepted", "fg_accept")}
    if early != predictions[1]["prefix"]["changed"]:
        raise ValueError("Prefix decisions disagree with the physical replay")
    results = {}
    for i, name in enumerate(left[0]):
        variance = left[1][..., i].var()

        def calc(data):
            return jump_terms(*(x[..., i] for x in data[1:4]), *data[4:], variance)

        x, d = calc(left)
        y, f = calc(right)
        expected = [v["parameters"][name] for v in predictions]
        np.testing.assert_allclose(x.mean(), expected[0]["original_esjd"]["mean"], rtol=1e-10)
        np.testing.assert_allclose(
            d["lag_product"], expected[0]["lag_product"], rtol=1e-10, atol=1e-12
        )
        d["expected_jump"] = mean_se(x)
        f["expected_jump"] = mean_se(y)
        results[str(name)] = {
            "original": d,
            "fitted": f,
            "paired_change": mean_se(y - x),
            "forecast": expected[0]["fitted_esjd"],
            "transferred": expected[1]["fitted_esjd"],
        }
    return {
        "prefix_differences": early,
        "prefix_proposals": p * left[4].shape[1],
        "retained_proposals": left[4].size,
        "acceptance": {
            "original": mean_se(left[4]),
            "fitted": mean_se(right[4]),
            "paired_change": mean_se(right[4] - left[4]),
        },
        "parameters": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.folder), indent=2, allow_nan=False) + "\n")
