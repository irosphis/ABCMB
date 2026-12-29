"""Compare posterior interval endpoints with Monte Carlo errors from split-chain counts."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import betaincinv

from diagnostics import ess
from reference.samples import NAMES, read_json


LEVELS = (0.025, 0.16, 0.5, 0.84, 0.975)


def quantile_errors(x):
    """Approximate MCSE using the indicator ESS and beta order-statistic intervals."""
    x = np.asarray(x)
    if x.ndim != 2 or len(x) < 16 or len(x) % 4 or x.shape[1] < 2:
        raise ValueError("Use equally sized chains with retained length divisible by four")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite posterior draws")
    estimates = np.quantile(x, LEVELS)
    split = x.T.reshape(2 * x.shape[1], -1)
    errors = []
    for q, cutoff in zip(LEVELS, estimates, strict=True):
        indicator = split <= cutoff
        if indicator.all() or not indicator.any():
            raise ValueError("The sample cannot resolve this quantile")
        size = float(ess(indicator))
        # Vehtari et al. (2021). Use the central 68.27 percent
        # beta interval, then transform back through the empirical quantile.
        bounds = betaincinv(size * q + 1, size * (1 - q) + 1, [0.158655254, 0.841344746])
        low, high = np.quantile(x, bounds)
        errors.append(dict(q=q, estimate=float(cutoff), ess=size, mcse=float((high - low) / 2)))
    return errors


def load(stem):
    """Cross-check the quantiles and order against the retained-draw metadata."""
    summary = read_json(stem.with_suffix(".json"))
    if tuple(summary["quantile_levels"]) != LEVELS or summary["names"] != NAMES:
        raise ValueError("Expected the common 27-dimensional Planck summary")
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as src:
        x = src["x"]
        if src["names"].tolist() != NAMES or x.shape != (
            summary["kept_per_chain"],
            summary["run"]["chains"],
            len(NAMES),
        ):
            raise ValueError("Draws and summary disagree")
    result = {}
    for index, name in enumerate(NAMES[:6]):
        result[name] = quantile_errors(x[..., index])
        np.testing.assert_allclose(
            [item["estimate"] for item in result[name]],
            summary["parameters"][name]["quantiles"],
            rtol=1e-13,
            atol=1e-14,
        )
    return dict(
        source=summary["run"]["source"],
        diagnostics=summary["joint"],
        parameters=result,
    )


def contrast(first, second):
    """Compare independent runs. The five quantiles of a parameter are correlated."""
    result = {}
    for name in NAMES[:6]:
        a, b = first["parameters"][name], second["parameters"][name]
        items = []
        for x, y in zip(a, b, strict=True):
            if x["q"] != y["q"]:
                raise ValueError("Different quantile levels")
            diff = x["estimate"] - y["estimate"]
            pooled = float(np.hypot(x["mcse"], y["mcse"]))
            if not np.isfinite(pooled) or pooled <= 0:
                raise ValueError("The two samples cannot resolve the interval endpoint")
            items.append(
                dict(q=x["q"], difference=diff, pooled_mcse=pooled, mcse_units=diff / pooled)
            )
        result[name] = items
    return result


def run(first, second, output):
    if first.resolve() == second.resolve():
        raise ValueError("Use independent samples")
    a, b = load(first), load(second)
    result = dict(first=a, second=b, difference=contrast(a, b))
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first", type=Path)
    cli.add_argument("second", type=Path)
    cli.add_argument("output", type=Path)
    run(**vars(cli.parse_args()))
