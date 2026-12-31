"""Estimate six posterior means from independent HMC innovations.

The transition and the posterior sample file are untouched. This module
also runs on a standalone results archive with NumPy only.
"""

import argparse
import json
from pathlib import Path

import numpy as np


NAMES = ("omega_b", "omega_c", "h", "tau", "ln1e10As", "ns")
SIZES = (16, 32, 96)


def terms(previous, trial, probability, momentum, factor):
    """Conditional mean minus a zero-mean Gaussian term. Also usable inside jax.jit."""
    conditional = previous + probability[..., None] * (trial - previous)
    return conditional, conditional - momentum @ factor.T


def inputs(folder, stats):
    """Keep the first six momentum components only for a triangular physical map."""
    s = json.loads((folder / "summary.json").read_text())
    run = stats["run"]
    if not (
        s["integrator"] == "split"
        and s["steps"] == 1
        and s["pilot_kicks"]
        and s["separate_foreground"]
        and s["endpoint_lowE"] == "SimAll table"
        and s["seed"] == run["seed"]
        and s["chains"] == run["chains"]
        and s["completed"] == run["rounds"] == s["block"] * s["blocks"]
        and s["diagnostic_precision"] == run["diagnostic_precision"]
        and s["ode_precision"] == run["ode_precision"]
        and tuple(s["names"][:6]) == tuple(stats["names"][:6]) == NAMES
    ):
        raise ValueError("Expected a completed physical pilot-kick run with matching analysis")
    with np.load(folder / "metric.npz", allow_pickle=False) as m:
        root = m["root"]
    if root.shape != (27, 27) or np.any(np.triu(root, 1)) or not np.all(np.diag(root) > 0):
        raise ValueError("Expected the frozen lower triangular whitening map")
    # At the fixed transform center, the amplitude shear has zero derivative.
    factor = np.sin(s["dt"]) * np.array(s["scales"])[:6, None] * root[:6, :6]
    if s.get("warm_frame"):
        frame = s["warm_frame"]
        if frame != run.get("warm_frame") or frame["rounds"] > stats["discarded_per_chain"]:
            raise ValueError("Control coefficients must be fixed before production")
        factor = factor @ np.array(frame["factor"])[:6, :6]
    data = []
    for i in range(s["blocks"]):
        with np.load(folder / f"block_{i:04d}.npz", allow_pickle=False) as b:
            data.append(
                dict(
                    x=b["x"][..., :6],
                    trial=b["trial"][:, -1, :, :6],
                    momentum=b["p0"][..., :6],
                    prob=b["prob"],
                    accepted=b["accepted"],
                    delta=b["delta"],
                )
            )
    burn = stats["discarded_per_chain"]
    if burn < 1 or burn + stats["kept_per_chain"] != s["completed"]:
        raise ValueError("Need a preceding position at the fixed analysis cut")
    start = np.concatenate([b["x"] for b in data])[burn - 1]
    return dict(
        factor=factor,
        start=start,
        **{k: np.concatenate([b[k] for b in data])[burn:] for k in data[0] if k != "x"},
    )


def analyze(x, start, trial, prob, accepted, delta, momentum, factor):
    """Paired independent-chain errors with two alternative checks on serial dependence."""
    if x.ndim != 3:
        raise ValueError("Use retained rounds by chains by parameters")
    n, chains, dim = x.shape
    if (
        dim != len(NAMES)
        or chains < 4
        or n < 2
        or trial.shape != x.shape
        or momentum.shape != x.shape
        or start.shape != x.shape[1:]
        or factor.shape != (dim, dim)
        or any(v.shape != (n, chains) for v in (prob, accepted, delta))
        or accepted.dtype != np.bool_
        or not all(np.isfinite(v).all() for v in (x, start, trial, prob, delta, momentum, factor))
        or np.any((prob < 0) | (prob > 1))
        or np.any(np.triu(factor, 1))
        or np.any(np.diag(factor) <= 0)
    ):
        raise ValueError("Invalid innovations or transition layout")
    np.testing.assert_allclose(prob, np.exp(np.minimum(delta, 0)), rtol=1e-12, atol=1e-15)
    previous = np.concatenate((start[None], x[:-1]))
    np.testing.assert_allclose(
        x, np.where(accepted[..., None], trial, previous), rtol=1e-11, atol=1e-12
    )
    conditional, adjusted = terms(previous, trial, prob, momentum, factor)
    # A martingale difference has zero covariance with all its past values.
    # The uniform and momentum parts also have zero simultaneous covariance.
    variance = np.sum(factor**2, axis=1) + (
        (prob * (1 - prob))[..., None] * (trial - previous) ** 2
    ).mean((0, 1))
    change_se = np.sqrt(variance / (n * chains))
    series = np.stack([x, conditional, x - momentum @ factor.T, adjusted])
    per_chain = series.mean(axis=1)
    mean = per_chain.mean(axis=1)
    se = per_chain.std(axis=1, ddof=1) / np.sqrt(chains)
    if np.any(se <= 0):
        raise ValueError("Degenerate chain means")
    # Every resample uses exactly the same chain IDs for the two estimators.
    indices = np.random.default_rng(78123).integers(chains, size=(4096, chains))
    paired = per_chain[[0, 3]][:, indices].var(axis=2, ddof=1)
    valid = np.all(paired > 0, axis=(0, 2))
    if valid.sum() < 4000:
        raise ValueError("Too few nondegenerate paired resamples")
    interval = np.quantile(paired[0, valid] / paired[1, valid], [0.025, 0.975], axis=0)
    batches = {}
    for size in SIZES:
        if n % size or n < size * 2:
            continue
        v = series.reshape(4, -1, size, chains, dim).mean(2).var((1, 2), ddof=1)
        batches[str(size)] = v[0] / v[3]
    return {
        k: dict(
            raw_mean=mean[0, j],
            controlled_mean=mean[3, j],
            raw_chain_mcse=se[0, j],
            controlled_chain_mcse=se[3, j],
            variance_ratio=(se[0, j] / se[3, j]) ** 2,
            ratio_interval=interval[:, j].tolist(),
            mh_only_ratio=(se[0, j] / se[1, j]) ** 2,
            momentum_only_ratio=(se[0, j] / se[2, j]) ** 2,
            batch_ratios={size: v[j] for size, v in batches.items()},
            paired_change_se=change_se[j],
            paired_change_z=(mean[3, j] - mean[0, j]) / change_se[j],
        )
        for j, k in enumerate(NAMES)
    }


def report(path, source=None):
    stats = json.loads((path / "direct.json").read_text())
    if tuple(stats["names"][:6]) != NAMES:
        raise ValueError("Unexpected cosmological parameter order")
    with np.load(path / "direct.npz", allow_pickle=False) as draws:
        if draws["names"].tolist() != stats["names"]:
            raise ValueError("Incorrect positions for the control")
        x = draws["x"][..., :6]
    if x.shape[:2] != (stats["kept_per_chain"], stats["run"]["chains"]):
        raise ValueError("Incorrect number of retained samples")
    saved = path / "mean-inputs.npz"
    if source is None:
        with np.load(saved, allow_pickle=False) as f:
            args = dict(f)
    else:
        args = inputs(source, stats)
    parameters = analyze(x, **args)
    for name, item in parameters.items():
        np.testing.assert_allclose(
            item["raw_mean"], stats["parameters"][name]["mean"], atol=1e-12, rtol=1e-12
        )
    if source is not None:
        np.savez_compressed(saved, **args)
    return dict(
        method="conditional mean minus the fixed linear momentum contribution",
        seed=stats["run"]["seed"],
        source=stats["run"]["source"],
        rounds_retained=len(x),
        chains=x.shape[1],
        parameters=parameters,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--stream", type=Path, help="Extract innovations from audited raw blocks")
    args = parser.parse_args()
    result = report(args.analysis, args.stream)
    (args.analysis / "mean-control.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for key, item in result["parameters"].items():
        print(key, round(item["variance_ratio"], 2), round(item["paired_change_z"], 2))
