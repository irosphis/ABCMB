"""A separate conditional-mean diagnostic for the CLASS/ABCMB foreground contrast."""

import argparse
import json
from pathlib import Path

import numpy as np

from reference.paired_means import estimate
from modax_pe.mean_uncertainty import covariance_of_mean


def aligned(folder, name):
    meta = json.loads((folder / (name + ".json")).read_text())
    with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
        x = {k: f[k] for k in ("raw", "pool", "conditional")}
    with np.load(folder / (name + "-draws.npz"), allow_pickle=False) as f:
        if list(f["names"][9:]) != meta["names"]:
            raise ValueError("Mismatched foreground names")
        np.testing.assert_array_equal(f["x"][..., 9:], x["raw"])
    if not (
        meta["sky_count"] > 0
        and meta["max_sky_error"] < 1.0e-6
        and meta["max_error"] < 1.0e-8
        and meta["min_runner_up"] >= 1.0e-7
        and x["raw"].shape == x["pool"].shape
        and x["conditional"].shape == (*x["raw"].shape[:2], 16)
        and meta["draws"] == x["raw"].shape[0] * meta["chains"]
        and x["raw"].shape[1] == meta["chains"]
    ):
        raise ValueError("Incomplete foreground controls")
    idx = meta["columns"]
    if len(set(idx)) != 16 or any(j < 0 or j >= 18 for j in idx):
        raise ValueError("Missing conditional coordinates")
    return [meta["names"][i] for i in idx], {
        k: v if k == "conditional" else v[..., idx] for k, v in x.items()
    }


def compare(folder):
    names, src = aligned(folder, "band")
    other, dst = aligned(folder, "class")
    if names != other or src["raw"].shape != (288, 32, 16) or dst["raw"].shape != (1536, 4, 16):
        raise ValueError("Expected complete retained posteriors")
    with np.load(folder / "fg-corrections.npz", allow_pickle=False) as p:
        x, y = p["source"], p["destination"]
        odds = p["log_ratio"]
        if list(p["names"]) != names or odds.shape != (36, 32) or x.shape != (*odds.shape, 16):
            raise ValueError("Mismatch in paired data")
        with np.load(folder / "band-draws.npz", allow_pickle=False) as q:
            np.testing.assert_array_equal(q["x"][::8], p["x"])
    result = {}
    for method, values in src.items():
        # Both control estimators have the same unconditional expectation.
        # The change between models uses the analytic integrals of the
        # two different conditional densities on exactly the paired rows.
        if method == "raw":
            base = target = values[::8]
        else:
            base, target = x, y
        mu, move, pred, err, cov, kish = estimate(values, base, odds, destination=target)
        ref = dst[method]
        center = ref.mean((0, 1))
        error = {str(k): np.sqrt(np.diag(covariance_of_mean(ref, k))) for k in (16, 32, 64)}
        result[method] = {
            key: dict(
                source=float(mu[i]),
                shift=float(move[i]),
                shift_se=float(err[1, i]),
                predicted=float(pred[i]),
                predicted_se=float(err[2, i]),
                covariance=float(cov[i]),
                reference=float(center[i]),
                reference_se={k: float(e[i]) for k, e in error.items()},
                residual=float(pred[i] - center[i]),
                residual_in_mcse={
                    k: float((pred[i] - center[i]) / np.hypot(err[2, i], e[i]))
                    for k, e in error.items()
                },
            )
            for i, key in enumerate(names)
        }
    return dict(kish_fraction=kish, paired=odds.size, source=9216, reference=6144, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    a.output.write_text(json.dumps(compare(a.folder), indent=2, allow_nan=False) + "\n")
