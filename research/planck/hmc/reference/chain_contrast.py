"""Compare independently seeded endpoint chains, retaining the covariance among six means."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .diagnose import comparison, write
from .samples import NAMES


def read(path):
    """Bind diagnostic summaries to the rejected and accepted positions after burn-in."""
    info = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as raw:
        x = raw["x"]
        names = list(raw["names"])
    if (
        names != NAMES
        or info["names"] != NAMES
        or x.shape != (info["kept_per_chain"], info["run"]["chains"], len(names))
        or info["quantile_levels"] != [0.025, 0.16, 0.5, 0.84, 0.975]
        or not np.isfinite(x).all()
    ):
        raise ValueError("Unexpected physical chains or parameter order")
    for i, key in enumerate(names):
        v = info["parameters"][key]
        np.testing.assert_allclose(x[..., i].mean(0), v["by_chain"], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(x[..., i].mean(), v["mean"], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(x[..., i].std(ddof=1), v["sd"], rtol=1e-11)
        np.testing.assert_allclose(
            np.quantile(x[..., i], info["quantile_levels"]),
            v["quantiles"],
            rtol=1e-11,
            atol=1e-12,
        )
    return info, x


def mean_covariance(x, length):
    """Non-overlapping batch means, keeping chains separate, in physical units."""
    if x.ndim != 3 or x.shape[2] < 6 or x.shape[1] < 2 or length < 1:
        raise ValueError("Need a positive length and multiple chains with six parameters")
    n, c, _ = x.shape
    count, tail = divmod(n, length)
    if count < 4 or tail or not np.isfinite(x).all():
        raise ValueError("Use at least four whole batches per chain and finite draws")
    means = x[..., :6].reshape(count, length, c, 6).mean(1).reshape(count * c, 6)
    return np.cov(means, rowvar=False) / len(means)


def joint(a, b, length):
    """Squared distance of the six-mean shift under independent Monte Carlo errors."""
    cov = mean_covariance(a, length) + mean_covariance(b, length)
    delta = a[..., :6].mean((0, 1)) - b[..., :6].mean((0, 1))
    whitened = np.linalg.solve(np.linalg.cholesky(cov), delta)
    return dict(
        rounds=length,
        batches=[len(t) // length * t.shape[1] for t in (a, b)],
        covariance=cov.tolist(),
        mcse=np.sqrt(np.diag(cov)).tolist(),
        squared_distance=float(whitened @ whitened),
    )


def compare(first, second, dest, lengths):
    """Use distinct seeds. Shared random streams require a paired estimator instead."""
    a, x = read(first)
    b, y = read(second)
    if np.array_equal(x, y) or (
        a["run"].get("seed") is not None and a["run"]["seed"] == b["run"].get("seed")
    ):
        raise ValueError("Independent streams are required")
    result = comparison(a, b)
    result.update(
        names=NAMES,
        quantile_levels=a["quantile_levels"],
        joint_order=NAMES[:6],
        joint_by_batch=[joint(x, y, s) for s in lengths],
        max_abs_correlation_mcse=float(np.max(np.abs(result["correlation_mcse_units"]))),
    )
    for name in NAMES:
        u, v = (report["parameters"][name] for report in (a, b))
        result["parameters"][name].update(
            means=[u["mean"], v["mean"]],
            standard_deviations=[u["sd"], v["sd"]],
            quantile_difference=(np.array(u["quantiles"]) - np.array(v["quantiles"])).tolist(),
        )
    dest.parent.mkdir(exist_ok=True, parents=True)
    write(result, dest.with_suffix(".json"))
    with dest.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "parameter",
                "first_mean",
                "second_mean",
                "first_sd",
                "second_sd",
                "first_q16",
                "first_q84",
                "second_q16",
                "second_q84",
                "difference",
                "pooled_mcse",
                "mcse_units",
                "posterior_sd_units",
                "sd_ratio",
            ]
        )
        for name in NAMES:
            diff = result["parameters"][name]
            quantiles = [r["parameters"][name]["quantiles"][i] for r in (a, b) for i in (1, 3)]
            writer.writerow(
                [
                    name,
                    *diff["means"],
                    *diff["standard_deviations"],
                    *quantiles,
                    *(
                        diff[k]
                        for k in (
                            "difference",
                            "pooled_mcse",
                            "mcse_units",
                            "posterior_sd_units",
                            "sd_ratio",
                        )
                    ),
                ]
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    result = compare(args.first, args.second, args.output, args.batches)
    if args.plot:
        from .contours import plot

        plot(args.first, args.second, args.output.with_name(args.output.name + "-corner"), False)
    for key in NAMES[:6]:
        row = result["parameters"][key]
        print(key, *row["means"], row["posterior_sd_units"], row["mcse_units"])
    for row in result["joint_by_batch"]:
        print("Batch length", row["rounds"], "squared distance", row["squared_distance"])
