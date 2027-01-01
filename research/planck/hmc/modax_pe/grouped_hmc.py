"""Reduce matched live-Jacobian chains without access to a GPU or Planck data."""

import argparse
import json
from pathlib import Path

import numpy as np

from .band_hmc_report import check_pair, job
from .residual_record import read


def effect(x, y, names):
    """Normalize by the reference marginal SD. Keep the chain as the Monte Carlo unit."""
    if x.shape != y.shape or x.ndim != 3 or x.shape[-1] != len(names) or x.shape[1] < 2:
        raise ValueError("Require equal-length trajectories in the same chain order")
    sd = x.reshape(-1, len(names)).std(axis=0, ddof=1)
    if not (np.isfinite(sd).all() and np.all(sd > 0) and np.isfinite(y).all()):
        raise ValueError("Empty or nonfinite chain")
    per_chain = np.mean(y - x, axis=0) / sd
    mean = per_chain.mean(axis=0)
    error = per_chain.std(axis=0, ddof=1) / np.sqrt(x.shape[1])
    return {
        key: dict(shift_in_sd=float(d), paired_mcse_in_sd=float(se))
        for key, d, se in zip(names, mean, error, strict=True)
    }


def reduce(paths):
    reference = None
    records = []
    for folder in paths:
        log, info, draws = job(folder, live=True, grouped=True)
        cuda = folder / "cuda" if (folder / "cuda").is_dir() else folder
        path = cuda / "out/compile_together.json"
        compiled = read(path)
        if compiled["variant"] != "together" or [a["phase"] for a in compiled["images"]] != [
            0,
            2,
            3,
        ]:
            raise ValueError("Unexpected live evolution specialization")
        images = [a["sha256"] for a in compiled["images"]]
        info["evolution_images"] = images
        info["prebuild_s"] = compiled["elapsed_s"]
        info["cache_hits"] = [a["cache_hits"] for a in compiled["images"]]
        if reference is None:
            reference = log, info, draws
        else:
            first, base, x = reference
            comparison = base["integrator"] != info["integrator"]
            check_pair(first, log, compare_integrators=comparison)
            if base["evolution_images"] != images:
                raise ValueError("Perturbation kernels differ")
            info["relative_to_first"] = dict(
                different_integrators=comparison,
                gradients_ratio=info["live_gradients"] / base["live_gradients"],
                metrics_identical=base["metric_sha256"] == info["metric_sha256"],
                active_rate=base["active_blocks_s"] / info["active_blocks_s"],
                program_rate=base["session_wall_s"] / info["session_wall_s"],
                bulk_per_program_s_ratio=info["min_joint_bulk_per_second"]
                / base["min_joint_bulk_per_second"],
                paired=effect(x, draws, log["names"]),
            )
        records.append(info)
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("runs", nargs="+", type=Path)
    a = cli.parse_args()
    a.output.write_text(json.dumps(reduce(a.runs), indent=2, allow_nan=False) + "\n")
