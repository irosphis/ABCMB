"""Independently reduce the two restart controls and the short angular solve."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry

from . import band_force as base, horizon_trial as trial, packed_trial
from .measure import digest
from .residual_record import PARAMETERS, SCORES, read
from .same_board import monitor
from .warp_cost import verify


def rescore(path, arm):
    saved = read(path / f"{arm}-cobaya.json")
    files = {f"horizon/{arm}_{i:03d}.npz" for i in range(6)}
    errors = np.array([row["max_abs"] for row in saved["files"].values()])
    if (
        saved["count"] != 48
        or set(saved["files"]) != files
        or tuple(saved["components"]) != SCORES
        or errors.shape != (6, 4)
        or not np.all((errors >= 0) & (errors <= 1e-8))
        or any(entry["n"] != 8 for entry in saved["files"].values())
    ):
        raise ValueError("Inconsistent identical-spectrum CPU check")
    np.testing.assert_array_equal(errors.max(0), saved["max_abs"])
    return saved["max_abs"]


def pair(left, right, scales):
    residual = (right["parts"] - left["parts"])[:, :3].sum(1)

    def norm(x):
        return np.linalg.norm(x[:, :6] * scales[:6], axis=1)

    force = norm(right["grad"] - left["grad"]) / np.maximum(norm(left["grad"]), 1e-30)
    return dict(
        **packed_trial.compare(left, right, scales),
        total_mean=float(residual.mean()),
        total_centered_rms=float(residual.std()),
        total_max_abs=float(abs(residual).max()),
        relative_force_quantiles=np.percentile(force, [0, 50, 95, 100]).tolist(),
    )


def workload(work):
    counts = work.sum((0, 1), dtype=np.int64)
    attempts = counts[:, 2] + 3 * counts[:, 5] - counts[:, 6]
    return {
        "attempts": attempts.tolist(),
        "full_statistics": counts.tolist(),
        "total_attempts": int(attempts.sum()),
    }


def resample(folder, log, stacks, scales):
    checks = []
    for j, radius in enumerate(base.STEPS):
        saved = log["finite_differences"][j]
        with np.load(folder / f"secants_{j:03d}.npz", allow_pickle=False) as secants:
            if radius != float(secants["radius"]) or radius != saved["radius"]:
                raise ValueError("Inconsistent perturbation radius")
            item = {}
            for arm, stack in stacks.items():
                expected = saved["arms"][arm]
                values = secants[arm]
                if values.shape != (16, 4) or not np.isfinite(values).all():
                    raise ArithmeticError("Invalid finite-difference scores")
                plus, minus = values[:12:2], values[1:12:2]
                analytic = stack["grad"][0, :6] * scales[:6]
                fd = base.difference(plus, minus, radius)
                delta = base.relative(analytic, fd)
                changed = int(np.count_nonzero(plus[:, 2] != minus[:, 2]))
                np.testing.assert_allclose(analytic, expected["analytic"], rtol=1e-11, atol=1e-12)
                np.testing.assert_allclose(fd, expected["numerical"], rtol=1e-11, atol=1e-12)
                np.testing.assert_allclose(delta, expected["relative"], rtol=1e-10, atol=1e-13)
                if changed != expected["simall_changes"]:
                    raise ValueError("SimAll changes differ")
                item[arm] = dict(
                    analytic=analytic.tolist(),
                    numerical=fd.tolist(),
                    relative=delta,
                    simall_changes=changed,
                )
        checks.append(dict(radius=radius, arms=item))
    return checks


def report(out, results):
    folder = out / "horizon"
    log = read(folder / "summary.json")
    if (
        log["name"] != "horizon"
        or log["input_sha256"] != base.MATCHED
        or len(log["names"]) != 27
        or tuple(log["names"][:6]) != PARAMETERS
        or log["smooth_terms"] != [0, 1, 3]
        or log["lens_reconstruction"]
        or log["response_optics"] != "sources"
        or log["binaries"] != trial.baseline_checks(out)
        or log["end"] < log["physical_end"]
    ):
        raise ValueError("Expected matched T4 horizon comparison")
    scales = np.array(log["scales"])
    if scales.shape != (27,) or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Invalid physical scales")
    full = {}
    for arm in trial.ARMS:
        records = []
        for i in range(6):
            with np.load(folder / f"{arm}_{i:03d}.npz", allow_pickle=False) as f:
                v = dict(f)
            base.validate(*(v[k] for k in ("c", "parts", "grad", "stats")))
            verify(v["stats"], v["work"], 500)
            if v["work"].shape != (8, 164, 4 + (arm != "original"), 7):
                raise ValueError("Incorrect interval count")
            records.append(v)
        if digest(np.stack([v["rows"] for v in records])) != base.MATCHED:
            raise ValueError("Unpaired inputs")
        full[arm] = {
            key: np.concatenate([v[key] for v in records], axis=int(key == "jac"))
            for key in records[0]
        }
    timing = trial.summary(log["calls"])
    if timing != log["comparison"]:
        raise ValueError("Inconsistent timing record")
    pairs = {}
    for a, b in combinations(trial.ARMS, 2):
        for key in ("rows", "recorded"):
            np.testing.assert_array_equal(full[a][key], full[b][key])
        pairs[a + "_to_" + b] = pair(full[a], full[b], scales)
    return dict(
        code="horizon-force",
        input_sha256=base.MATCHED,
        positions=48,
        device=log["device"],
        jax=log["jax"],
        packages=log["packages"],
        kernel=log["kernel"],
        binaries=log["binaries"],
        phase_scale=log["phase_scale"],
        latest_match=log["latest_match"],
        dl_order=["TT", "EE", "BB", "TE"],
        score_order=log["components"],
        names=log["names"],
        relative_force_percentiles=[0, 50, 95, 100],
        timing=timing,
        first=log["first_s"],
        hardware=monitor(telemetry(out / "gpu_samples.csv"), [(log["start"], log["end"])]),
        work={arm: workload(full[arm]["work"]) for arm in trial.ARMS},
        pairs=pairs,
        finite_differences=resample(folder, log, full, scales),
        cobaya={arm: rescore(results, arm) for arm in trial.ARMS},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "results", "output"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    result = report(a.out, a.results)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["timing"])
