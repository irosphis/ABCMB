"""Compare a banded ABCMB posterior plus a paired shift with independent CLASS draws."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def estimate(full, subset, log_ratio, *, destination=None):
    """Delete a whole chain from both terms to preserve their covariance."""
    if (
        full.ndim != 3
        or subset.ndim != 3
        or full.shape[1:] != subset.shape[1:]
        or not 0 < len(subset) <= len(full)
        or full.shape[1] < 3
        or subset.shape[:2] != log_ratio.shape
        or not all(np.isfinite(a).all() for a in (full, subset, log_ratio))
    ):
        raise ValueError("Require finite paired draws in time, chain and parameter order")
    if destination is None:
        destination = subset
    elif destination.shape != subset.shape or not np.isfinite(destination).all():
        raise ValueError("Require corresponding finite destination statistics")
    weights = np.exp(log_ratio - log_ratio.max())
    weights /= weights.mean()
    n = full.shape[1]
    if np.max(weights.sum(0)) >= weights.sum():
        raise ValueError("The paired weights collapse onto a single chain")

    def moments(keep):
        center = full[:, keep].mean(axis=(0, 1))
        sub = subset[:, keep]
        w = weights[:, keep]
        shift = ((destination[:, keep] - sub.mean(axis=(0, 1))) * w[..., None]).sum(
            axis=(0, 1)
        ) / w.sum()
        return np.stack((center, shift, center + shift))

    index = np.arange(n)
    center, shift, prediction = moments(index)
    omitted = np.stack([moments(index != i) for i in index])
    residual = omitted - omitted.mean(0)
    cov = (n - 1) / n * np.einsum("nip,njp->ijp", residual, residual)
    standard = np.sqrt(cov[np.arange(3), np.arange(3)])
    return center, shift, prediction, standard, cov[0, 1], float(1 / np.mean(weights**2))


def calculate(folder, analysis):
    meta = json.loads((folder / "config.json").read_text())
    names = meta["names"]
    live = meta["integrator"] == "verlet"
    chains = meta["chains"]
    if live:
        matched = (
            meta["profile"]["name"] in ("weighted164", "guarded164")
            and (meta["first"], chains) in ((129, 8), (65, 32))
            and meta["seed"] == 821379
        )
        prefix = "ABCMB-direct"
    else:
        matched = (
            meta["integrator"] == "split"
            and meta["profile"]["name"] == "disco"
            and (meta["first"], chains) == (97, 32)
        )
        prefix = "ABCMB-split"
    if meta["level"] != "base" or not matched or meta["stride"] != 8 or len(set(names)) != 27:
        raise ValueError("Require a complete banded sample and the reference CLASS prescription")
    rounds = np.arange(meta["first"], 4 * (meta["first"] - 1) + 1)
    draws = np.genfromtxt(analysis / f"{prefix}-HMC-27.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(draws["round"], np.repeat(rounds, chains))
    np.testing.assert_array_equal(draws["chain"], np.tile(np.arange(1, chains + 1), len(rounds)))

    def series(keys):
        return np.stack([draws[k] for k in keys], axis=-1).reshape(len(rounds), chains, -1)

    full = series(names)
    scores = series(["Plik", "Commander", "SimAll", "log_prior"])
    paired = sorted(folder.glob("row_*.npz"))
    if [p.name for p in paired] != [f"row_{r:06d}.npz" for r in rounds[::8]]:
        raise ValueError("Need all post-adaptation groups")
    delta = []
    for i, path in enumerate(paired):
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["x"], full[8 * i])
            np.testing.assert_array_equal(saved["abcmb"], scores[8 * i])
            delta.append(saved["cobaya"] - saved["abcmb"])
    delta = np.stack(delta)
    np.testing.assert_allclose(delta[..., 3], delta[0, 0, 3], rtol=0, atol=1e-9)
    center, shift, prediction, errors, cov, kish = estimate(full, full[::8], delta[..., :3].sum(-1))

    with (analysis / f"{prefix}-vs-class.csv").open() as rows:
        table = list(csv.DictReader(rows))
    by_source = {}
    for row in table:
        by_source.setdefault(row["source"], {})[row["name"]] = row
    ref = by_source.pop("Cobaya-CLASS-HMC")
    if len(table) != 54 or len(by_source) != 1:
        raise ValueError("Require one ABCMB and one independent CLASS posterior")
    source, base = by_source.popitem()
    ok = (
        source == meta.get("live_source", "ABCMB-modax-direct-band164")
        and ("guarded164" in source) == (meta["profile"]["name"] == "guarded164")
        if live
        else source.endswith(
            (
                "-disco",
                "-disco-weighted164",
                "-disco-combined164",
                "-disco-combined164-rodas",
                "-disco-combined164-hydrogen",
                "-disco-combined164-binary",
            )
        )
    )
    if not ok or set(base) != set(ref) or set(ref) != set(names):
        raise ValueError("Wrong numerical model or parameters")
    params = {}
    for j, name in enumerate(names):
        np.testing.assert_allclose(center[j], float(base[name]["mean"]), rtol=1e-12, atol=1e-13)
        other = float(ref[name]["mean"])
        cpu_error = float(ref[name]["mcse"])
        change = prediction[j] - other
        mcse = np.hypot(errors[2, j], cpu_error)
        sd = float(base[name]["sd"])
        params[name] = dict(
            source=center[j],
            source_mcse=errors[0, j],
            source_sd=sd,
            shift=shift[j],
            shift_in_sd=shift[j] / sd,
            shift_mcse=errors[1, j],
            covariance=cov[j],
            predicted=prediction[j],
            predicted_mcse=errors[2, j],
            reference=other,
            reference_mcse=cpu_error,
            residual=change,
            residual_in_sd=change / sd,
            pooled_mcse=mcse,
            residual_in_mcse=change / mcse,
        )
    return dict(
        source=source,
        destination="CLASS base",
        draws=full.shape[0] * full.shape[1],
        paired_positions=int(np.prod(delta.shape[:2])),
        kish_fraction=kish,
        source_sha256=meta["source_sha256"],
        parameters=params,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("paired", "analysis", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    report = calculate(a.paired, a.analysis)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
