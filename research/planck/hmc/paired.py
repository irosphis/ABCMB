"""Summarize the two JVP paths at identical HMC positions (NumPy only)."""

import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def difference(new, old, scale, suffix):
    """All errors are per chain. Preserve small denominators in the raw norms."""
    def get(name):
        return new[name + suffix]

    np.testing.assert_array_equal(get("x"), old["x"])
    for field in ("force", "c", "jac", "parts"):
        assert np.isfinite(get(field)).all() and np.isfinite(old[field]).all()
    jac_res = np.linalg.norm(get("jac") - old["jac"], axis=-1)
    jac_ref = np.linalg.norm(old["jac"], axis=-1)
    score = get("parts") - old["parts"]
    force = (get("force") - old["force"]) * scale
    ref = old["force"] * scale
    return dict(
        component_delta=score,
        planck_delta=score[:, :3].sum(axis=-1),
        spectrum_peak_delta=np.max(abs(get("c") - old["c"]), axis=-1)
        / np.max(abs(old["c"]), axis=-1),
        te_max_abs=np.max(abs(get("c")[:, 3] - old["c"][:, 3]), axis=-1),
        jacobian_l2=jac_res,
        jacobian_reference_norm=jac_ref,
        jacobian_relative=jac_res / jac_ref,
        force_scaled_delta=force,
        cosmo_force_relative=np.linalg.norm(force[:, :6], axis=-1)
        / np.linalg.norm(ref[:, :6], axis=-1),
    )


def summarize(folder, candidate=None):
    meta = json.loads((folder / "summary.json").read_text())
    saves = meta.get("paired_saves", False)
    assert meta["paired_implicit"] or saves
    if saves and candidate is not None:
        raise ValueError("A save comparison uses the paired run alone")
    steps = meta["L"]
    trial = folder if candidate is None else candidate
    trial_meta = json.loads((trial / "summary.json").read_text())
    assert trial_meta["names"] == meta["names"] and trial_meta["scale"] == meta["scale"]
    assert trial_meta["device"] == meta["device"]
    scale = np.array(meta["scale"])
    matched = [
        difference(read(trial / "seed.npz"), read(folder / "reference_seed.npz"), scale, "")
    ]
    for i, move in enumerate(meta["moves"]):
        assert move["label"] == "hmc" and move["i"] == i
        proposal = read(folder / f"hmc_{i}.npz")
        for k in range(steps):
            reference = read(folder / f"reference_{i}_{k}.npz")
            if candidate is None:
                matched.append(difference(proposal, reference, scale, f"_step{k}"))
            else:
                values = read(candidate / f"matched_{i}_{k}.npz")
                matched.append(difference(values, reference, scale, ""))

    def maximum(key, axis=None):
        return np.max(np.abs([r[key] for r in matched]), axis=axis)

    def durations(prefix):
        names = ["bg", "pe", "cls", "score", "pullback"]
        run = meta if prefix.endswith("reference") else trial_meta
        rows = [e for e in run["events"] if e["phase"].startswith(prefix + "_")]
        phases = [e["phase"] for e in rows]
        expected = [f"{prefix}_{key}" for key in names]
        n = 1 if prefix.startswith("init_") else len(matched) - 1
        assert phases == expected * n
        secs = np.array([e["seconds"] for e in rows]).reshape(n, -1)
        return dict(
            count=n,
            per_stage=dict(zip(names, secs.mean(axis=0))),
            perturbations=secs[:, 1],
            total=secs.sum(axis=1),
            mean=secs.sum(axis=1).mean(),
            compile_events=sum(e["xla_s"] for e in rows),
        )

    phase = "g" if candidate is None else "matched"
    times = {key: durations(key) for key in ("init_g", phase, "init_reference", "reference")}
    new = times[phase]
    old = times["reference"]
    assert new["compile_events"] == old["compile_events"] == 0
    return dict(
        device=meta["device"],
        mode=trial_meta.get("implicit_jvp", True),
        paired_saves=saves,
        spectra=["TT", "EE", "BB", "TE"],
        names=meta["names"],
        scales=meta["scale"],
        matched_points=2 * len(matched),
        times=times,
        perturbation_speedup=old["perturbations"].mean() / new["perturbations"].mean(),
        gradient_speedup=old["mean"] / new["mean"],
        hmc_rounds=[e["seconds"] for e in trial_meta["moves"]],
        accepted=int(sum(sum(e["accept"]) for e in trial_meta["moves"])),
        max_planck=maximum("planck_delta"),
        max_parts=maximum("component_delta", (0, 1)),
        max_peak_normalized=maximum("spectrum_peak_delta", (0, 1)),
        max_te_abs=maximum("te_max_abs"),
        max_jacobian_relative=maximum("jacobian_relative", (0, 2)),
        max_cosmo_force_relative=maximum("cosmo_force_relative"),
        max_scaled_delta=maximum("force_scaled_delta", (0, 1)),
        batches=matched,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--candidate", type=Path, help="Additional run on the same inputs")
    args = parser.parse_args()
    root = args.candidate or args.folder
    report = summarize(args.folder, args.candidate)
    text = json.dumps(report, default=lambda x: np.asarray(x).tolist(), indent=2, allow_nan=False)
    (root.parent / "paired.json").write_text(text + "\n")
    for k, v in report.items():
        if k not in ("batches", "scales", "names"):
            print(k, v)
