"""Compare proposal forces under one immutable physical CUDA target and metric."""

import argparse
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry

from modax_pe.replay_direct import audit
from modax_pe.roundtrip import compare as check_reverse


def stats(x):
    a = np.asarray(x)
    return dict(
        rms=float(np.sqrt(np.mean(a * a))),
        maximum=float(np.max(abs(a))),
        median_abs=float(np.median(abs(a))),
    )


def replay(meta):
    records = meta["fp64_replay"]
    entries = records["entries"]
    blocks, rows, steps, chains = (meta[k] for k in ("blocks", "block", "steps", "chains"))
    key = [(s["block"], s["proposal"], s["step"]) for s in entries]
    wanted = [
        (i, j, k)
        for i in range(blocks)
        for j in range(rows)
        for k in range(steps)
        if j == 0 or k + 1 == steps
    ]
    if key != wanted or not all(
        e["endpoint"] == (k + 1 == steps) for e, (_, _, k) in zip(entries, wanted, strict=True)
    ):
        raise ValueError("Missing FP64 checks")
    q = dict(wall_s=records["end"] - records["start"])
    for interior in (False, True):
        sub = [e for e in entries if e["endpoint"] != interior]
        delta = np.asarray([s["delta_parts"] for s in sub]).reshape(-1, 4)
        force = np.asarray([s["force_rel"] for s in sub])
        if not (np.isfinite(delta).all() and np.isfinite(force).all()):
            raise ValueError("Invalid audit")
        if len(delta) != chains * len(sub):
            raise ValueError("Chain axis")
        q["inside" if interior else "endpoint"] = dict(
            rows=len(delta),
            loglike=stats(delta[:, :3].sum(1)),
            force_rel=stats(force),
            lowE_changes=int((abs(delta[:, 2]) > 1e-9).sum()),
            prior_max=float(np.max(abs(delta[:, 3]))),
        )
    return q


def round_trip(path, meta):
    last = meta["blocks"] - 1
    if last:
        with np.load(path / f"block_{last - 1:04d}.npz", allow_pickle=False) as ref:
            first, parts = ref["z"][-1], ref["retained"][-1]
    else:
        with np.load(path / "initial.npz", allow_pickle=False) as ref:
            first, parts = ref["z"], ref["parts"]
    with (
        np.load(path / f"block_{last:04d}.npz", allow_pickle=False) as f,
        np.load(path / "reverse.npz", allow_pickle=False) as r,
    ):
        got = check_reverse((None, first, None, None, parts), f, r)
    actual = meta["reverse"]
    if any(actual[k] != v for k, v in got.items()):
        raise ArithmeticError("Round trip summary differs from the stored trajectories")
    return dict(**got, seconds=actual["end"] - actual["start"])


def measure(base):
    samples = telemetry(base / "gpu_samples.csv")
    data = {}
    initial = {}
    checkpoints = {}
    momenta = None
    shared = None
    for k in ("scansmooth", "scanguide", "scanmixed"):
        path = base / k
        v = json.loads((path / "summary.json").read_text())
        if (
            v["name"] != "cuda"
            or v["endpoint_lowE"] != "SimAll table"
            or v["lowE_force"] != ("omitted" if k == "scansmooth" else "one-bin secant")
        ):
            raise ValueError("Incorrect proposal or target for " + k)
        common = {
            tag: v[tag]
            for tag in (
                "names",
                "center",
                "scales",
                "device",
                "components",
                "seed",
                "steps",
                "block",
                "blocks",
                "dt",
                "chains",
                "ridge",
                "independent_rows",
                "packages",
                "jax",
                "clock",
                "options",
                "metric_sha256",
                "projection",
                "host",
            )
        }
        if shared is None:
            shared = common
        if common != shared or ("interior" in v) != (k == "scanmixed"):
            raise ValueError("Settings differ")
        with np.load(path / "initial.npz") as f:
            initial[k] = dict(f)
        items = []
        for i in range(v["blocks"]):
            with np.load(path / f"block_{i:04d}.npz") as f:
                items.append({tag: f[tag] for tag in ("keys", "p0", "accepted", "z", "x")})
        saved = {tag: np.concatenate([x[tag] for x in items]) for tag in items[0]}
        if momenta is None:
            momenta = saved
        for tag in ("keys", "p0"):
            np.testing.assert_array_equal(momenta[tag], saved[tag])
        result = audit(path, samples)
        checkpoints[k] = saved
        interval = samples[(samples[:, 0] >= v["start"]) & (samples[:, 0] <= v["end"])]
        d = dict(
            replay=result,
            round_trip=round_trip(path, v),
            accepted_by_chain=saved["accepted"].sum(0).tolist(),
            session_excluding_replay_s=v["end"] - v["start"],
            device_peak_MiB=float(interval[:, 1].max()),
            warm_transitions_per_s=v["chains"] / result["per_round_s"],
            first_force_warm_s=v["force"]["median_s"],
            scan_build=v["scan_build"],
            method=v["lowE_force"],
            force_crosscheck=v["stage_to_force_relative"],
            force_rms_at_seed=stats(initial[k]["force"])["rms"],
        )
        if k == "scanmixed":
            d.update(interior=v["interior"], fp64_check=replay(v))
        data[k] = d
    comparison = {}
    for i, j in (("scansmooth", "scanguide"), ("scanguide", "scanmixed")):
        a, b = initial[i], initial[j]
        for t in ("z", "x", "ld"):
            np.testing.assert_array_equal(a[t], b[t])
        delta = checkpoints[j]["accepted"].astype(int) - checkpoints[i]["accepted"].astype(int)
        first = [None if not np.any(c) else int(np.flatnonzero(c)[0] + 1) for c in delta.T]
        comparison[i + "_to_" + j] = dict(
            score_change_at_seed=stats(b["parts"] - a["parts"]),
            force_change_at_seed=stats(b["force"] - a["force"]),
            sky_change_at_seed=stats(b["c"] - a["c"]),
            first_different_decision_by_chain=first,
            different_decisions=int(np.count_nonzero(delta)),
            speed_ratio=data[i]["replay"]["per_round_s"] / data[j]["replay"]["per_round_s"],
        )
    return dict(
        common=shared,
        arms=data,
        changes=comparison,
        telemetry_gap_s=float(np.diff(samples[:, 0]).max()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    results = measure(a.root)
    for k, d in results["arms"].items():
        x = d["replay"]
        print(k, x["acceptances"], x["decisions"], x["per_round_s"], x["mean_squared_jump_in_z"])
    a.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
