"""Block-based sensitivity of 27 mean comparisons to uncertainty and multiplicity.

These are within-run Monte Carlo errors conditional on the shared setup.
Block size and the Gaussian approximation matter. A compatibility band
does not establish solver equivalence.
"""

import argparse
import csv
from pathlib import Path
import json

import numpy as np


def covariance_of_mean(x, size):
    """Non-overlapping batch means within chains, retaining cross-parameter covariance."""
    n, chains, dim = x.shape
    if size < 1 or n % size or chains < 2 or size > n // 2 or not np.isfinite(x).all():
        raise ValueError("Use complete time blocks within each chain")
    blocks = x.reshape(n // size, size, chains, dim).mean(1).reshape(-1, dim)
    blocks -= blocks.mean(0)
    return (blocks.T @ blocks) / (len(blocks) * (len(blocks) - 1))


def contrast(a, b, size, paired):
    if paired:
        if a.shape != b.shape:
            raise ValueError("Paired runs must have the same shape")
        cov = covariance_of_mean(a - b, size)
    else:
        cov = covariance_of_mean(a, size) + covariance_of_mean(b, size)
    return a.mean((0, 1)) - b.mean((0, 1)), cov


def threshold(cov, normals):
    """95th percentile of the maximum standardized absolute Gaussian change."""
    errors = np.sqrt(np.diag(cov))
    if not np.all(np.isfinite(errors) & (errors > 0)):
        raise ValueError("Unidentified scale")
    r = cov / errors[:, None] / errors[None, :]
    return float(np.quantile(np.max(abs(normals @ np.linalg.cholesky(r).T), axis=1), 0.95))


def data(folder, key):
    path = folder / ("reference/class.npz" if key == "class" else f"{key}/direct.npz")
    with np.load(path, allow_pickle=False) as d:
        return tuple(d["names"].tolist()), d["x"]


def comparisons(folder):
    a = json.loads((folder / "physical-hmc.json").read_text())
    names, ref = data(folder, "class")
    if ref.shape != (1536, 4, 27) or len(names) != 27:
        raise ValueError("Unexpected CLASS population")
    inputs = {"class": ref}
    for k in ("primary", "offset", "opacity", "combined", "frame"):
        n, v = data(folder, k)
        if n != names or v.shape != (288, 32, 27):
            raise ValueError("Expected same coordinate order and retained physical chains")
        if a[k]["noise_sha256"] != a["frame"]["noise_sha256"] or a[k]["seed"] != a["frame"]["seed"]:
            raise ValueError("Paired transition random inputs do not match")
        inputs[k] = v
    normals = np.random.default_rng(14271).standard_normal((65536, len(names)))
    for left, right in [
        ("frame", "class"),
        ("combined", "class"),
        ("primary", "class"),
        ("frame", "combined"),
        ("combined", "opacity"),
        ("combined", "offset"),
        ("offset", "primary"),
        ("frame", "primary"),
    ]:
        x, y = inputs[left], inputs[right]
        scale = y.std((0, 1), ddof=1)
        for length in (16, 32, 48, 96):
            diff, cov = contrast(x, y, length, right != "class")
            error = np.sqrt(np.diag(cov))
            bound = threshold(cov, normals)
            for i, name in enumerate(names):
                yield dict(
                    left=left,
                    right=right,
                    block=length,
                    parameter=name,
                    change=diff[i],
                    mcse=error[i],
                    change_in_sd=diff[i] / scale[i],
                    standardized=diff[i] / error[i],
                    simultaneous_95=bound,
                    outside_95=bool(abs(diff[i]) > bound * error[i]),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(comparisons(args.folder))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
