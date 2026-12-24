"""Reconstruct matched timing and accuracy comparisons from the original NPZ files."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


def metadata(path):
    return json.loads((path / "summary.json").read_text())


def arrays(path, suffix=""):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k + suffix] for k in ("x", "c", "jac", "parts", "force")}


def combine(groups):
    return {key: np.concatenate([r[key] for r in groups], axis=int(key == "jac"))
            for key in groups[0]}


def collect(root, name, config, control):
    """The order is round, then integrator step, then chain. No rejected point is omitted."""
    path = root / name
    with_seed = config.get("chains", 2) == 2
    output = [arrays(path / "seed.npz")] if with_seed else []
    count = len(control["moves"]) * control["L"]
    if not with_seed:
        if 2 * count % config["chains"]:
            raise ValueError("Incomplete comparison batch")
        for j in range(2 * count // config["chains"]):
            output.append(arrays(path / f"batch_{j}.npz"))
    else:
        for i, move in enumerate(control["moves"]):
            assert move["label"] == "hmc" and move["i"] == i
            for k in range(control["L"]):
                if name == "control":
                    output.append(arrays(path / f"hmc_{i}.npz", f"_step{k}"))
                else:
                    output.append(arrays(path / f"matched_{i}_{k}.npz"))
    batch = combine(output)
    assert all(np.isfinite(x).all() for x in batch.values())
    return batch


def differences(data, baseline, scale):
    skip = len(baseline["x"]) - len(data["x"])
    if skip not in (0, 2):
        raise ValueError("Unexpected baseline length")
    ref = {k: v[:, skip:] if k == "jac" else v[skip:] for k, v in baseline.items()}
    np.testing.assert_array_equal(data["x"], ref["x"])
    dlog = data["parts"] - ref["parts"]
    total = dlog[:, :3].sum(axis=1)
    dforce = (data["force"] - ref["force"]) * scale
    f = ref["force"] * scale
    norm = lambda x: np.linalg.norm(x, axis=-1)
    residual = data["c"] - ref["c"]
    jac = norm(data["jac"] - ref["jac"]) / norm(ref["jac"])
    return dict(
        points=len(total),
        planck_delta=total.tolist(),
        max_abs_planck=float(abs(total).max()),
        planck_range=float(np.ptp(total)),
        components=dlog.tolist(),
        max_abs_component=abs(dlog).max(axis=0).tolist(),
        count_lowE_changes=int(np.count_nonzero(dlog[:, 2])),
        max_abs_te_uK2=float(np.max(abs(residual[:, 3]))),
        peak_normalized_spectra=(abs(residual).max(axis=-1) /
                                 abs(ref["c"]).max(axis=-1)).max(axis=0).tolist(),
        rel_l2_jacobian=jac.max(axis=1).tolist(),
        max_rel_l2_jacobian=float(jac.max()),
        max_scaled_force_per_parameter=abs(dforce).max(axis=0).tolist(),
        max_rel_cosmo_force=float(np.max(norm(dforce[:, :6]) / norm(f[:, :6]))),
    )


def timings(meta, label, telemetry):
    phases = ("bg", "pe", "cls", "score", "pullback")
    events = meta["events"]
    rows = [e for e in events if e["phase"].startswith(label + "_")]
    groups = len(rows) // len(phases)
    if not groups or [e["phase"] for e in rows] != [label + "_" + s for s in phases] * groups:
        raise ValueError("A measured batch is incomplete")
    if any(e["xla_s"] > 0 for e in rows):
        raise ValueError("A measured batch includes backend compilation")
    seconds = np.asarray([e["seconds"] for e in rows]).reshape(groups, -1)
    start = events[0]["wall"] - events[0]["seconds"]
    stop = max([e["wall"] for e in events] + [m["wall"] for m in meta["moves"]])
    diag = {e["phase"]: e["seconds"] for e in events
            if e["phase"] in ("prepare", "metric") or e["phase"].startswith("init_g_")}
    total = seconds.sum(axis=1)
    width = meta.get("chains", 2)
    samples = [mb for t, mb in telemetry if start <= t <= stop]
    hmc = [e for e in events if e["phase"].startswith("g_")]
    return dict(
        chains=width,
        grid=meta.get("grid", "original dense"),
        modes=meta.get("modes", 601),
        transfer_modes=meta.get("transfer_modes", 2499),
        batch_seconds=total.tolist(),
        stage_means=dict(zip(phases, seconds.mean(axis=0).tolist())),
        batch_mean=float(total.mean()),
        per_point=float(total.mean() / width),
        warm_points_per_hour=float(width * 3600 / total.mean()),
        first_calls=diag,
        timed_window_s=stop - start,
        xla_event_s=sum(e["xla_s"] for e in events),
        peak_jax_MiB=max(e["peak_bytes"] for e in events) / 2**20,
        sampled_gpu_MiB=max(samples, default=None),
        hmc_recompile_s=sum(e["xla_s"] for e in hmc),
        hmc_round_s=[m["seconds"] for m in meta["moves"]],
        accepted=sum(sum(m["accept"]) for m in meta["moves"]),
        decisions=sum(len(m["accept"]) for m in meta["moves"]),
    )


def report(root, variants):
    samples = []
    if (root / "gpu_samples.csv").is_file():
        with (root / "gpu_samples.csv").open() as f:
            for row in list(csv.reader(f))[1:]:
                t = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                samples.append((t.timestamp(), int(row[1].split()[0])))
    control = metadata(root / "control")
    scale = np.array(control["scale"])
    series, costs, diffs = {}, {}, {}
    for name in ("control", *variants):
        cfg = metadata(root / name)
        for k in ("jax", "blackjax", "device", "scale", "names", "center",
                  "indexed_saves", "implicit_jvp", "L", "dt", "seed"):
            assert cfg[k] == control[k], k
        assert cfg["indexed_saves"] and cfg["implicit_jvp"] is True
        if name != "control":
            assert cfg["row_major"] and cfg["grid"] == ("dense" if name == "dense" else "sparse")
        series[name] = collect(root, name, cfg, control)
        costs[name] = timings(cfg, "g" if name == "control" else "matched", samples)
        if name != "control":
            diffs[f"{name}_vs_control"] = differences(series[name], series["control"], scale)
        if name.startswith("batch"):
            diffs[f"{name}_vs_sparse"] = differences(series[name], series["sparse"], scale)
    if "dense" in variants:
        diffs["sparse_vs_dense"] = differences(series["sparse"], series["dense"], scale)
    return dict(device=control["device"], jax=control["jax"], blackjax=control["blackjax"],
                parameters=control["names"], scale=scale.tolist(), seed=control["seed"],
                components=["Plik TTTEEE", "Commander TT", "SimAll EE", "prior"],
                spectra=["TT", "EE", "BB", "TE"], timings=costs, comparison=diffs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--variants", nargs="*", default=["sparse", "batch4", "batch8", "dense"])
    p.add_argument("--output", type=Path, default=Path("measured.json"))
    args = p.parse_args()
    result = report(args.root, args.variants)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, r in result["timings"].items():
        print(name, f'{r["batch_mean"]:.3f} s per batch, {r["per_point"]:.3f} s per point',
              r["hmc_round_s"], r["accepted"], r["decisions"], r["sampled_gpu_MiB"])
    for name, r in result["comparison"].items():
        print(name, r["max_abs_planck"], r["max_rel_cosmo_force"], r["max_abs_component"])
