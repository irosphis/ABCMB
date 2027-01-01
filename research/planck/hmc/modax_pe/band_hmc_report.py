"""Paired diagnostics for direct HMC with a new physical derivative at every drift."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from .residual_record import read, SCORES


def verify_balance(balance, signature, paths, reverse_paths):
    """Check the audit of the proposal density against this chain and its last block."""
    if (
        balance["stream_sha256"] != signature
        or balance["decisions"] != paths
        or balance["changed"] != 0
        or balance["fresh"]["paths"] != reverse_paths
        or set(balance["max_abs"]) != {
            "log_ratio", "forward_momentum", "reverse_momentum", "probability"
        }
        or not all(0 <= v <= 2e-9 for v in balance["max_abs"].values())
    ):
        raise ValueError("Invalid live rotation proposal-density audit")


def job(folder, *, live, grouped=False):
    """Read a controller workspace or an extracted direct-HMC archive."""
    cuda = folder / "cuda" if (folder / "cuda").is_dir() else folder
    results = folder / "results" if (folder / "results").is_dir() else folder
    run = cuda / "runtime" if (cuda / "runtime").is_dir() else cuda / "run"
    h = read(cuda / "out/stream/summary.json")
    base = results / "analysis"
    stats = read(base / "direct.json")
    perf = read(base / "performance.json")
    reverse = read(base / "reverse.json")
    decisions = read(base / "decisions.json")
    cls = read(base / "class-contrast.json")
    check = read(results / "cobaya.json")
    code = (run / "commit.txt").read_text().strip()
    if grouped and not live:
        raise ValueError("Grouped scheduling requires a live physical force")
    chains, blocks = (32, 32) if grouped else (8, 64)
    rounds = 8 * blocks
    retained = 3 * rounds // 4
    paths = chains * rounds
    rotating = h.get("integrator") == "live_rotation"
    if rotating and not (
        grouped
        and h.get("frame_rounds") == 48
        and h.get("warm_frame")
        and h.get("separate_foreground")
        and not h.get("drift_queue")
    ):
        raise ValueError("Expected the matched live rotation with a 48-round discarded prefix")
    steps, dt = (1, np.pi / 2) if rotating else (3, 0.4)
    # Initial derivatives, initial endpoints, one saved orbit and one
    # foreground sky per block, plus the last reverse orbit.
    checks = chains * (2 + (steps + 1) * blocks + steps)
    if (
        not re.fullmatch("[0-9a-f]{40}", code)
        or h["device"] != "Tesla T4"
        or h["endpoint_lowE"] != "SimAll table"
        or h["lens_reconstruction"]
        or (h["seed"], h["chains"], h["steps"], h["dt"], h["blocks"], h["block"])
        != (821379, chains, steps, dt, blocks, 8)
        or h["completed"] != rounds
        or len(h["series"]) != blocks
        or h["foreground"] != 512
        or h.get("multiple_try")
        or not h["column_pullback"]
        or not h["retained_columns"]
        or stats["discarded_per_chain"] != rounds - retained
        or stats["kept_per_chain"] != retained
        or stats["names"] != h["names"]
        or cls["first"] != stats["run"]["source"]
        or cls["second"] != "Cobaya-CLASS-HMC"
        or bool(h.get("live_band")) != live
        or h["diagnostic_precision"] != live
        or h["ode_precision"] != ("single" if live else "double")
        or perf["physical_gradients_per_proposal"] != steps
        or perf["pilot_kicks"]
        or decisions["decisions"] != paths
        or reverse["paths"] != 8 * chains
        or check["count"] != checks
        or tuple(check["components"]) != SCORES
        or not np.all(np.abs(check["max_abs"]) < 1e-8)
    ):
        raise ValueError("Missing decisions or inconsistent direct trajectory configuration")
    if live:
        from .stream_analysis import live_source

        if live_source(h) != stats["run"]["source"]:
            raise ValueError("Unlabeled banded direct sample")
    with np.load(base / "direct.npz", allow_pickle=False) as a:
        x = a["x"]
        if (
            x.shape != (retained, chains, 27)
            or list(a["names"]) != h["names"]
            or not np.isfinite(x).all()
        ):
            raise ValueError("Unexpected production sample")
    names = h["names"]
    np.testing.assert_allclose(
        x.mean(axis=(0, 1)), [stats["parameters"][k]["mean"] for k in names], rtol=1e-11, atol=1e-12
    )
    activetime = np.array([a["first_s"] for a in h["series"]])
    np.testing.assert_allclose(activetime.sum(), perf["active_blocks_s"], atol=1.0e-5)
    np.testing.assert_allclose(decisions["acceptances"] / paths, stats["run"]["acceptance"])
    result = dict(
        code=code,
        source=stats["run"]["source"],
        seed=h["seed"],
        jax=h["jax"],
        device=h["device"],
        packages=h["packages"],
        precision=h["ode_precision"],
        metric_sha256=h["metric_sha256"],
        largest_initial_curvature=max(h["curvature"]["max_eigenvalue_after"]),
        quantile_levels=stats["quantile_levels"],
        live_gradients=paths * steps,
        paths=paths,
        kept=retained * chains,
        initial_joint_s=h["initial_joint"]["first_s"],
        host_setup_s=h["host_setup_s"],
        scan_compile_s=h["scan_build"]["compile_s"],
        force_compile_s=h["force_build"]["compile_s"],
        round_p10_p90_s=np.quantile(activetime / 8, [0.1, 0.9]).tolist(),
        sampled_peak_MiB=perf["session_peak_MiB"],
        peak_jax_bytes=max(v["peak_bytes"] for v in h["series"]),
        **{
            key: perf[key]
            for key in (
                "force",
                "per_round_s",
                "active_blocks_s",
                "through_first_block_s",
                "session_wall_s",
                "session_with_reverse_s",
                "min_joint_bulk_per_second",
            )
        },
        **{
            key: decisions[key]
            for key in (
                "acceptances",
                "foreground",
                "changed_without_lowE",
                "mean_probability",
                "maximum_abs_log_ratio",
            )
        },
        over_1000=stats["run"]["over_1000"],
        reverse=reverse,
        cosmology=stats["cosmology"],
        joint=stats["joint"],
        check={key: check[key] for key in ("count", "max_abs")},
        class_means={k: cls["parameters"][k]["mcse_units"] for k in names[:6]},
        class_differences=cls["parameters"],
        class_correlations=cls["correlations"],
        class_correlations_mcse=cls["correlation_mcse_units"],
        parameters={
            k: {tag: v for tag, v in stats["parameters"][k].items() if tag != "by_chain"}
            for k in names[:6]
        },
    )
    if rotating:
        # The CLI writes a one-element list. Re-reduce the saved blocks when
        # examining a standalone controller archive without a CLI audit.
        balance_file = base / "endpoint-balance.json"
        if balance_file.exists():
            (balance,) = json.loads(balance_file.read_text())
        else:
            from .endpoint_balance import audit

            balance = audit(cuda / "out/stream")
        verify_balance(balance, h["stream_sha256"], paths, 8 * chains)
        result["proposal_balance"] = balance
    if grouped:
        from .chain_groups import live_work

        schedule = live_work(h)
        if (
            perf["production_host"] != schedule
            or h["group_size"] != 8
            or h["chain_groups"] != 4
            or schedule["force"]["calls"] * h["group_size"] != result["live_gradients"]
            or sum(block["accept"] for block in h["series"]) != result["acceptances"]
        ):
            raise ValueError("Grouped and retained work disagree")
        result.update(
            chains=chains,
            rounds=rounds,
            integrator=h.get("integrator", "verlet"),
            steps=steps,
            dt=dt,
            frame_rounds=h.get("frame_rounds", 0),
            hmc_coordinates=perf["hmc_coordinates"],
            live_band=h["live_band"],
            prefetch_check=h["prefetch_check"],
            production_host=schedule,
            passive_comparison=h.get("passive_comparison"),
            drift_queue=bool(h.get("drift_queue")),
            drift_comparison=perf.get("drift_comparison"),
            session_with_controls_s=perf.get("session_with_controls_s"),
            proposals_per_active_s=paths / result["active_blocks_s"],
            gradients_per_active_s=result["live_gradients"] / result["active_blocks_s"],
            min_bulk_per_active_s=result["joint"]["min_ess_bulk"] / result["active_blocks_s"],
        )
    return h, result, x


def check_pair(a, b, *, compare_integrators=False):
    for key in (
        "device",
        "jax",
        "names",
        "seed",
        "packages",
        "pilot",
        "center",
        "scales",
        "components",
        "lowE_force",
        "chains",
        "steps",
        "dt",
        "foreground",
        "block",
        "blocks",
    ):
        if compare_integrators and key in ("steps", "dt"):
            continue
        if a[key] != b[key]:
            raise ValueError(f"Unmatched {key}")
    if a["pilot"]["positions_sha256"] != b["pilot"]["positions_sha256"]:
        raise ValueError("Different CLASS starting positions")


def report(old, live):
    a, before, x = job(old, live=False)
    b, after, y = job(live, live=True)
    check_pair(a, b)
    delta = (y - x).mean(axis=0)
    sd = x.reshape(-1, 27).std(axis=0, ddof=1)
    ratios = delta.mean(axis=0) / sd
    errors = delta.std(axis=0, ddof=1) / np.sqrt(delta.shape[0]) / sd
    intervals = {}
    for k in (
        "force",
        "per_round_s",
        "active_blocks_s",
        "session_wall_s",
        "session_with_reverse_s",
    ):
        intervals[k] = before[k] / after[k]
    # The earlier job compiled inside the session. Charge the new job
    # separately for the same three images built without a private cache.
    cuda = live / "cuda" if (live / "cuda").is_dir() else live
    cached = read(cuda / "out/compile_together.json")
    path = live / "cold/compile_together.json"
    if not path.exists():
        path = live.resolve().parent / "v218-response/cuda/out/compile_together.json"
    cold = read(path)

    def images(log):
        return [o["sha256"] for o in log["images"]]

    if (
        len(images(cached)) != 3
        or images(cached) != images(cold)
        or not all(v["cache_hits"] == 1 for v in cached["images"])
        or not all(v["cache_hits"] == 0 for v in cold["images"])
    ):
        raise ValueError("Expected a matched cold and cached CUDA build")
    intervals["min_joint_bulk_per_second"] = (
        after["min_joint_bulk_per_second"] / before["min_joint_bulk_per_second"]
    )
    return dict(
        previous=before,
        live=after,
        speed_ratios=intervals,
        external_build=dict(
            cold_s=cold["elapsed_s"],
            cached_s=cached["elapsed_s"],
            sha256=images(cold),
            estimated_cold_ratio=before["session_wall_s"]
            / (after["session_wall_s"] + cold["elapsed_s"]),
        ),
        identical_metric=before["metric_sha256"] == after["metric_sha256"],
        cosmology_correlation_change=(
            np.corrcoef(y.reshape(-1, 27)[:, :6].T) - np.corrcoef(x.reshape(-1, 27)[:, :6].T)
        ).tolist(),
        paired_mean_change={
            key: dict(in_previous_sd=float(delta), chain_se_in_previous_sd=float(err))
            for key, delta, err in zip(a["names"], ratios, errors, strict=True)
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("old", "live", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(report(args.old, args.live), indent=2, allow_nan=False) + "\n")
