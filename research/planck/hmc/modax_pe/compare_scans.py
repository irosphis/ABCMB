"""Compare two direct HMC scans on identical seeds, coordinates and mass matrices."""

import argparse
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry


def read(p):
    return json.loads(p.read_text())


def arrays(p):
    with np.load(p, allow_pickle=False) as f:
        x = dict(f)
    assert all(np.isfinite(v).all() for v in x.values())
    return x


def close_sky(a, b, scales):
    np.testing.assert_array_equal(a["x"], b["x"])
    ell = np.arange(a["c"].shape[-1])
    delta = (b["c"] - a["c"]) * (ell * (ell + 1.0) / (2 * np.pi))
    comp = b["parts"] - a["parts"]
    g, h = (v["grad"] * scales for v in (a, b))
    return dict(
        delta_parts=comp.tolist(),
        delta_like=comp[:, :3].sum(-1).tolist(),
        max_abs_Dl_uK2=np.max(abs(delta), axis=(0, 2)).tolist(),
        relative_force=(
            np.linalg.norm((h - g)[:, :6], axis=-1) / np.linalg.norm(g[:, :6], axis=-1)
        ).tolist(),
        max_scaled_nuisance=np.max(abs((h - g)[:, 6:]), axis=-1).tolist(),
    )


def audit(root, replays):
    t = telemetry(root / "gpu_samples.csv")
    methods = {}
    pairs = []
    for method in ("scancuda", "scanmodax"):
        folder = root / method
        r = read(folder / "summary.json")
        checks = read(replays / (method + ".json"))
        assert r["name"] == method[4:] and checks["chains"] == r["chains"]
        assert checks["decisions"] == r["completed"] * r["chains"]
        assert checks["batch_drifts"] == r["completed"] * r["steps"]
        assert r["independent_rows"] and not r["alternative"]["independent_rows"]
        assert r["completed"] == r["blocks"] * r["block"] and r["blocks"] > 1
        peak = t[(t[:, 0] >= r["start"]) & (t[:, 0] <= r["end"]), 1]
        if not len(peak):
            raise ValueError("Missing session board measurements")
        series = [arrays(folder / f"block_{i:04d}.npz") for i in range(r["blocks"])]
        vec = {
            name: np.concatenate([a[name] for a in series])
            for name in ("accepted", "delta", "prob", "z", "p0", "keys")
        }
        assert vec["accepted"].sum() == checks["acceptances"]
        np.testing.assert_allclose(
            np.max(abs(vec["delta"])), checks["maximum_abs_log_ratio"], atol=1.0e-9
        )
        pairs.append((r, vec, arrays(folder / "metric.npz"), arrays(folder / "baseline.npz")))
        inc = r["force"]["median_s"]
        direct = r["alternative"]["cost"]["median_s"]
        methods[method] = dict(
            session_s=r["end"] - r["start"],
            through_first_block_s=r["series"][0]["end"] - r["start"],
            scan_elapsed_s=r["series"][-1]["end"] - r["series"][0]["start"],
            accept_by_chain=vec["accepted"].sum(0).tolist(),
            whole_board_peak_MiB=float(peak.max()),
            warm_proposals_per_s=r["chains"] / checks["per_round_s"],
            mean_s_per_batched_drift_from_warm_round=checks["per_round_s"] / r["steps"],
            independent_over_direct=inc / direct,
            replay=checks,
            **{
                k: r[k]
                for k in (
                    "host",
                    "background_bytes_per_round",
                    "staged",
                    "staged_last_s",
                    "stage_to_force_abs",
                    "stage_to_force_relative",
                    "stage_to_force_components",
                    "force_build",
                    "force",
                    "alternative",
                    "scan_build",
                    "setup_s",
                    "options",
                )
            },
        )
    (x, u, a, base), (y, v, b, alt) = pairs
    shared = (
        "names",
        "center",
        "scales",
        "components",
        "steps",
        "block",
        "blocks",
        "chains",
        "dt",
        "seed",
        "ridge",
        "independent_rows",
        "device",
        "jax",
        "packages",
        "clock",
        "metric_sha256",
        "projection",
        "host",
    )
    for k in shared:
        if x[k] != y[k]:
            raise ValueError("Different " + k)
    for k in ("x", "shift", "root", "scale", "ridge"):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ("keys", "p0"):
        np.testing.assert_array_equal(u[k], v[k])
    changed = u["accepted"] != v["accepted"]
    first = [None if not mask.any() else int(np.flatnonzero(mask)[0] + 1) for mask in changed.T]
    if x["end"] > y["start"]:
        raise ValueError("Expected sequential runs in CUDA, modax order")
    interval = t[(t[:, 0] >= x["start"]) & (t[:, 0] <= y["end"]), 0]
    return dict(
        common={k: x[k] for k in shared},
        max_abs_log_ratio_difference=float(np.max(abs(u["delta"] - v["delta"]))),
        max_abs_probability_difference=float(np.max(abs(u["prob"] - v["prob"]))),
        max_abs_position_difference=float(np.max(abs(u["z"] - v["z"]))),
        methods=methods,
        initial_physical_comparison=close_sky(base, alt, np.asarray(x["scales"])),
        same_momenta_and_decision_keys=True,
        first_distinct_decision_by_chain=first,
        number_distinct_decisions=int(changed.sum()),
        caution="Only the initial positions are matched. Conditional scores along later trajectories need not refer to the same cosmology.",
        scan_speed_ratio_cuda_over_modax=methods["scancuda"]["replay"]["per_round_s"]
        / methods["scanmodax"]["replay"]["per_round_s"],
        maximum_telemetry_gap_s=float(np.diff(interval).max()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("replays", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = audit(args.root, args.replays)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k, r in result["methods"].items():
        print(
            k,
            r["accept_by_chain"],
            r["session_s"],
            r["replay"]["per_round_s"],
            r["independent_over_direct"],
        )
    print(result["initial_physical_comparison"], result["number_distinct_decisions"])
