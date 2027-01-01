"""Compare equal-length, common-seed split HMC runs, including host overlap.

Run on the original output folders or on extracted result bundles.
No likelihood or accelerator packages are required.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .residual_record import PARAMETERS, read


def width_replay(log):
    """Validate and reduce matched endpoint calls outside the chain clock."""
    replay = log["warp_comparison"]
    groups = replay["groups"]
    if log["value_group_size"] != 32 or 32 * len(groups) != log["chains"]:
        raise ValueError("Unexpected number or size of matched physical batches")
    times, work = [], []
    for i, group in enumerate(groups):
        if len(group) != 4:
            raise ValueError("Expected four alternating pairs per group")
        for j, run in enumerate(group):
            t = [run["seconds"][k] for k in ("16", "32")]
            order = ["16", "32"] if (i + j) % 2 == 0 else ["32", "16"]
            counters = np.array([run[k] for k in ("attempts", "slots16", "slots32")])
            if (
                run["order"] != order
                or not np.isfinite(t).all()
                or min(t) <= 0
                or not np.isclose(t[0] / t[1], run["ratio"], atol=0, rtol=1e-12)
                or run["history_values"] != 32 * 164 * 500 * 5
                or any(
                    run[k] != 0
                    for k in ("changed", "max_abs", "changed_modes", "changed_intervals")
                )
                or counters.shape != (3, 4)
                or np.any(counters[0] < 0)
                or np.any(counters[1:] < counters[0])
                or np.any(counters[1:] % 32)
                or (j and not np.array_equal(counters, work[-1]))
            ):
                raise ValueError("Unmatched two-call and single-call ODE replay")
            times.append(t)
            work.append(counters)
    t = np.array(times)
    attempts, narrow, wide = np.sum(work[::4], axis=(0, 2)).tolist()
    if not wide or not narrow:
        raise ValueError("Empty ODE workload")
    return dict(
        rows=32 * len(groups),
        pairs=len(times),
        exact_entries_per_pass=32 * 164 * 500 * 5 * len(groups),
        median_two_calls_s=float(np.median(t[:, 0])),
        median_one_call_s=float(np.median(t[:, 1])),
        median_rate_ratio=float(np.median(t[:, 0] / t[:, 1])),
        faster_pairs=int(np.sum(t[:, 1] < t[:, 0])),
        attempts_per_pass=attempts,
        slots16=narrow,
        slots32=wide,
        cold_s=replay["first"],
        groups=groups,
    )


def measure(path):
    result = path / "results" if (path / "results").is_dir() else path
    machine = path / "cuda" if (path / "cuda").is_dir() else path
    run = machine / ("run" if (machine / "run").is_dir() else "runtime")
    files = result / "analysis"
    log = read(machine / "out/stream/summary.json")
    audit = read(result / "cobaya.json")
    decisions = read(files / "decisions.json")
    reverse = read(files / "reverse.json")
    response = read(files / "response-check.json")
    perf = read(files / "performance.json")
    stats = read(files / "direct.json")
    contrast = read(files / "class-contrast.json")
    name = stats["run"]["source"]
    chains = log["chains"]
    with np.load(files / "direct.npz", allow_pickle=False) as f:
        draws = f["x"]
        if f["names"].tolist() != stats["names"] or draws.shape != (288, chains, 27):
            raise ValueError("Expect 288 retained states per chain")
    if (
        log["completed"] != 384
        or log["seed"] != 728391
        or log["lens_reconstruction"]
        or stats["discarded_per_chain"] != 96
        or perf["warm_frame"]["rounds"] != 64
        or decisions["decisions"] != 384 * chains
        or chains not in (32, 64)
        or perf["pilot_points"] != 16
        or perf["physical_gradients_per_proposal"] != 0
        or not perf["multiple_try"]
        or perf["foreground_candidates"] != 512
        or perf["radial_coverage"]["proposals"] != 384 * chains
        or response["stream_sha256"] != log["stream_sha256"]
        or response["measured_positions"] != 48 * chains
        or contrast["first"] != name
        or contrast["second"] != "Cobaya-CLASS-HMC"
        or audit["count"] != 16 + 2 * chains * (48 + 1)
        or max(audit["max_abs"]) > 1e-7
        or reverse["paths"] != 8 * chains
        or reverse["lowE_mismatches"]
    ):
        raise ValueError("Incomplete or inconsistent Planck run")
    series = log["series"]
    warm = np.array([block["first_s"] for block in series[1:]]) / 8
    jobs = [h for block in series for h in block["host"]]
    host = {
        k: sum(h[k] for h in jobs) for k in ["calls", "producer_s", "visible_s", "queued", "ready"]
    }
    if (
        len(series) != 48
        or host["calls"] != log["value_groups"] * 384
        or sum(b["accept"] for b in series) != decisions["acceptances"]
    ):
        raise ValueError("Incomplete queue or decision history")
    np.testing.assert_allclose(np.median(warm), perf["per_round_s"])
    np.testing.assert_allclose(
        draws.mean(axis=(0, 1)),
        [stats["parameters"][n]["mean"] for n in stats["names"]],
        rtol=1e-10,
        atol=1e-12,
    )
    parameters = {
        n: {k: v for k, v in stats["parameters"][n].items() if k != "by_chain"}
        for n in stats["names"]
    }
    report = dict(
        code=(run / "commit.txt").read_text().strip(),
        evolution_profile=perf.get("evolution_profile"),
        projection_profile=perf.get("projection_profile"),
        device=log["device"],
        jax=log["jax"],
        packages=log["packages"],
        step_angle=log["dt"],
        num_steps=log["steps"],
        lowe_proposal=log["lowE_force"],
        target=name,
        seed=log["seed"],
        chains=log["chains"],
        rounds=log["completed"],
        discard=stats["discarded_per_chain"],
        pilot_sha256=perf["pilot_bank"]["sha256"],
        response_sha256=perf["pilot_response_sha256"],
        pilot_build_s=perf["pilot_bank"]["original_joint_s"],
        acceptances=decisions["acceptances"],
        attempts=decisions["decisions"],
        changed_without_lowE=decisions["changed_without_lowE"],
        foreground=decisions["foreground"],
        max_abs_log_ratio=decisions["maximum_abs_log_ratio"],
        warm_round_s=perf["per_round_s"],
        warm_p10_p90_s=np.quantile(warm, [0.1, 0.9]).tolist(),
        attempts_per_second=perf["orbits_per_second"],
        model_s=perf["setup_s"],
        host_setup_s=perf["host_setup_s"],
        scan_compile_s=perf["scan_build"]["compile_s"],
        force_compile_s=perf["force_build"]["compile_s"],
        scan_lower_s=perf["scan_build"]["lower_s"],
        active_s=perf["active_blocks_s"],
        first_block_s=perf["through_first_block_s"],
        forward_s=perf["session_wall_s"],
        with_reverse_s=perf["session_with_reverse_s"],
        host=host,
        sampled_peak_MiB=perf["session_peak_MiB"],
        allocator_peak_bytes=max(b["peak_bytes"] for b in series),
        min_joint_bulk_per_wall_s=perf["min_joint_bulk_per_second"],
        min_cosmology_bulk_per_wall_s=perf["min_cosmology_bulk_per_second"],
        cosmology=stats["cosmology"],
        joint=stats["joint"],
        parameters=parameters,
        class_contrast=contrast["parameters"],
        reverse=reverse,
        coverage={k: v for k, v in perf["radial_coverage"].items() if k != "fallback_per_chain"},
        force_replay_max=response["residuals"]["active"]["max_abs"],
        cpu_scores=audit["count"],
        cpu_component_max_abs=audit["max_abs"],
    )
    if log.get("warp_comparison"):
        report["width_replay"] = width_replay(log)
    return report, draws


def compare(paths):
    data = [measure(p) for p in paths]
    first, x = data[0]
    for current, y in data[1:]:
        if any(
            current[k] != first[k] for k in ("seed", "chains", "pilot_sha256", "response_sha256")
        ):
            raise ValueError("Need common starting bank, response and seed")
        # Chain identities, including the underlying random streams, stay paired.
        # This is a run-to-run difference, not an importance reweighting estimate.
        if list(current["parameters"]) != list(first["parameters"]):
            raise ValueError("Parameter order differs across runs")
        paired = (y - x).mean(axis=0)
        dl = {}
        for i, n in enumerate(first["parameters"]):
            sd = first["parameters"][n]["sd"]
            dl[n] = dict(
                change_in_sd=float(paired[:, i].mean() / sd),
                chain_se_in_sd=float(paired[:, i].std(ddof=1) / np.sqrt(len(paired)) / sd),
            )
        current["relative_to_first"] = dict(
            warm_rate=current["attempts_per_second"] / first["attempts_per_second"],
            wall_rate=first["forward_s"] / current["forward_s"],
            min_joint_bulk_rate=current["min_joint_bulk_per_wall_s"]
            / first["min_joint_bulk_per_wall_s"],
            paired_parameters=dl,
            max_abs_cosmology_change=max(abs(dl[n]["change_in_sd"]) for n in PARAMETERS),
        )
    return [r for r, _ in data]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    a = p.parse_args()
    a.out.write_text(json.dumps(compare(a.paths), indent=2, allow_nan=False) + "\n")
