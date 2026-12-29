"""Compare independent split HMC schedules with a common orbit length and metric."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from reference.samples import NAMES, read_json


def work(x, scale, seconds, random, samples=10000):
    """Equal weight per cosmological variable. Keep each time series intact."""
    if x.ndim != 3 or x.shape[2] != 6 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("Supply six cosmological parameters for each transition and chain")
    if scale.shape != (6,) or not np.all(scale > 0) or not np.isfinite(scale).all():
        raise ValueError("Need a common reference SD for every cosmological parameter")
    if not np.isfinite(x).all() or not seconds > 0 or not np.isfinite(seconds):
        raise ValueError("Invalid draws or time")
    per_chain = np.mean((np.diff(x, axis=0) / scale) ** 2, axis=0)
    chains = len(per_chain)
    indices = random.integers(0, chains, (samples, chains))
    values = per_chain.mean(axis=1)
    rates = values[indices].sum(axis=1) / seconds
    return dict(
        by_parameter=per_chain.mean(axis=0).tolist(),
        mean=float(values.mean()),
        per_second=float(values.sum() / seconds),
        per_second_interval=np.quantile(rates, [0.025, 0.975]).tolist(),
    ), rates


def metric_change(reference, current, tolerance):
    """Compare whitened momenta rather than raw Cholesky coefficients."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid metric tolerance")
    for key in ("pilot_root", "pilot_mean", "x", "scale", "shift"):
        np.testing.assert_array_equal(reference[key], current[key], err_msg=key)
    for row in (reference, current):
        np.testing.assert_allclose(
            row["origin"] @ row["root"].T + row["shift"],
            np.broadcast_to(row["pilot_mean"], row["shift"].shape),
            atol=1.0e-11,
            rtol=0,
        )
    root = reference["root"]
    # If p has unit norm, this bounds the difference between the
    # two mapped steps, expressed in the first schedule's coordinates.
    relative = np.linalg.solve(root, current["root"] - root)
    operator = float(np.linalg.norm(relative, 2))
    origin = float(np.max(np.abs(current["origin"] - reference["origin"])))
    if not np.isfinite(operator + origin) or max(operator, origin) > tolerance:
        raise ValueError(f"Unmatched pilot transport {operator}, {origin}")
    return dict(relative_operator=operator, max_origin_change=origin)


def compute(reference, jobs, *, metric_tolerance=0.0):
    scale = np.array([reference["parameters"][k]["sd"] for k in NAMES[:6]])
    numbers, ratios = {}, {}
    generator = np.random.default_rng(729347)
    reference_meta = None
    seeds = set()
    for label, path in jobs:
        log = read_json(path / "out/stream/summary.json")
        stats = read_json(path / "analysis/direct.json")
        perf = read_json(path / "analysis/performance.json")
        review = read_json(path / "analysis/decisions.json")
        backward = read_json(path / "analysis/reverse.json")
        if (
            label in numbers
            or log["seed"] in seeds
            or log["integrator"] != "split"
            or log["diagnostic_precision"]
            or log["endpoint_lowE"] != "SimAll table"
            or log["lens_reconstruction"]
            or stats["names"] != NAMES
            or log["names"] != stats["names"]
            or stats["run"]["seed"] != log["seed"]
            or log["completed"] != log["block"] * log["blocks"]
            or log["completed"] * log["chains"] != review["decisions"]
        ):
            raise ValueError("Need complete, independently seeded split HMC runs")
        seeds.add(log["seed"])
        invariant = {
            k: log[k]
            for k in (
                "chains",
                "block",
                "components",
                "endpoint",
                "target_options",
                "endpoint_sky",
                "force_options",
                "kick_scale",
                "foreground",
                "lowE_force",
                "chain_groups",
                "value_groups",
                "interleave",
                "amplitude",
            )
        }
        invariant["duration"] = log["dt"] * log["steps"]
        invariant["kick_ode_directions"] = log.get("kick_ode_directions", 4)
        with np.load(path / "out/stream/metric.npz", allow_pickle=False) as src:
            metric = dict(src)
        for field, key in (("root", "metric_sha256"), ("origin", "origin_sha256")):
            if sha256(np.ascontiguousarray(metric[field]).tobytes()).hexdigest() != log[key]:
                raise ValueError(f"Corrupt {field}")
        if reference_meta is None:
            reference_meta = invariant
            reference_metric = metric
        change = metric_change(reference_metric, metric, metric_tolerance)
        if metric_tolerance == 0:
            for field in ("root", "origin"):
                if reference_metric[field].tobytes() != metric[field].tobytes():
                    raise ValueError(f"Need bit-identical {field}")

        if invariant != reference_meta:
            changed = [k for k in invariant if invariant[k] != reference_meta[k]]
            raise ValueError(f"Changed physical inputs or scheduling controls {changed}")
        with np.load(path / "analysis/direct.npz", allow_pickle=False) as f:
            x = f["x"]
            if f["names"].tolist() != NAMES or x.shape != (
                stats["kept_per_chain"],
                log["chains"],
                27,
            ):
                raise ValueError("Retained trajectory shape or parameter order differs")
        t = perf["per_round_s"]
        displacement, sample = work(x[..., :6], scale, t, generator)
        if not numbers:
            base = label
            baseline = sample
            rate = displacement["per_second"]
            if np.any(sample <= 0):
                raise ValueError("The reference schedule has no motion in a bootstrap replicate")
        ratios[label] = dict(
            relative_to=base,
            estimate=displacement["per_second"] / rate,
            interval=np.quantile(sample / baseline, [0.025, 0.975]).tolist(),
        )
        joint = stats["joint"]
        reportable = (
            backward["lowE_mismatches"] == 0
            and joint["max_rhat"] <= 1.01
            and min(joint["min_ess_bulk"], joint["min_ess_tail"]) >= 400
        )
        numbers[label] = dict(
            metric_sha256=log["metric_sha256"],
            origin_sha256=log["origin_sha256"],
            metric_difference=change,
            seed=log["seed"],
            rounds=log["completed"],
            kept_per_chain=stats["kept_per_chain"],
            duration=invariant["duration"],
            outer=log["steps"],
            inner=log.get("inner_steps", 1),
            hmc_coordinates=9 if log.get("separate_foreground", False) else len(NAMES),
            group_pullback=log.get("group_pullback", False),
            per_round_s=t,
            transitions_per_second=log["chains"] / t,
            seconds_through_sampling=perf["session_wall_s"],
            seconds_through_reverse=perf["session_with_reverse_s"],
            peak_MiB=perf["session_peak_MiB"],
            primary_accepted=review["acceptances"],
            decisions=review["decisions"],
            foreground=review.get("foreground"),
            acceptance=stats["run"]["acceptance"],
            reverse=backward,
            motion=displacement,
            cosmology=stats["cosmology"],
            joint=joint,
            meets_diagnostic_cut=reportable,
            min_cosmology_bulk_per_wall_s=perf["min_cosmology_bulk_per_second"],
            min_joint_bulk_per_wall_s=perf["min_joint_bulk_per_second"],
        )
    if len(numbers) < 2:
        raise ValueError("Compare at least two different schedules")
    return dict(
        parameters=NAMES[:6],
        common_sd=scale.tolist(),
        reference=reference["run"]["source"],
        bootstrap=dict(
            seed=729347,
            replicates=10000,
            probabilities=[0.025, 0.975],
            unit="whole retained chain",
            timing="held fixed",
        ),
        common=reference_meta,
        metric_tolerance=metric_tolerance,
        schedules=numbers,
        relative_motion_per_second=ratios,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("jobs", nargs="+", metavar="LABEL=FOLDER")
    parser.add_argument("--metric-tolerance", type=float, default=0.0)
    args = parser.parse_args()
    folders = [item.split("=", 1) for item in args.jobs]
    result = compute(
        read_json(args.reference),
        [(k, Path(v)) for k, v in folders],
        metric_tolerance=args.metric_tolerance,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["relative_motion_per_second"])
