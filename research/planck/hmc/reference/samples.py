"""Read exact endpoint chains and independent weighted Cobaya records."""

import json
from pathlib import Path

import numpy as np

FIXTURE = json.loads((Path(__file__).resolve().parents[1]/"stage/points.json").read_text())
NAMES = FIXTURE["names"]
STAGES = ("proposal", "background", "perturbations", "projection", "score", "correction")


def read_json(path):
    return json.loads(path.read_text())


def class_resolution(cfg):
    """Reject ambiguous accuracy tags before contrasting independent chains."""
    if "reference_level" not in cfg and "reference_overrides" not in cfg:
        return {}
    from forward.class_anchor import RESOLUTIONS

    level = cfg.get("reference_level")
    if (
        "reference_workers" not in cfg
        or level not in ("refined", "tight")
        or cfg.get("reference_overrides") != RESOLUTIONS[level]
    ):
        raise ValueError("Inconsistent CLASS resolution metadata")
    return dict(reference_level=level, reference_overrides=dict(RESOLUTIONS[level]))


def blocks(folder):
    """Read contiguous immutable blocks. Ignore a block beyond the last recorded round."""
    report = read_json(folder/"summary.json")
    limit = report["completed"]
    start = 0
    for path in sorted(folder.glob("block_*.npz")):
        _, lo, hi = path.stem.split("_")
        a, b = int(lo), int(hi)
        if b > limit:
            continue
        if a != start or a >= b:
            raise ValueError(f"Overlapping blocks or missing samples before {path}")
        with np.load(path) as f:
            arrays = dict(f)
        if any(len(x) != b-a or not np.isfinite(x).all() for x in arrays.values()):
            raise ValueError(f"Incorrect length or non-finite value in {path}")
        yield arrays
        start = b
    if start != limit:
        raise ValueError(f"Only {start} of {limit} steps available locally")


def gpu(folder):
    report = read_json(folder/"summary.json")
    cfg = report["config"]
    resolution = class_resolution(cfg)
    if cfg["names"] != NAMES or cfg["target"] != ["Plik_TTTEEE", "Commander_TT", "SimAll_EE", "prior"]:
        raise ValueError("Expected 27 parameters and the three-component Planck target")
    chunks = list(blocks(folder))
    if not chunks:
        raise ValueError("No complete GPU block")
    a = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    refresh = cfg.get("foreground", 0)
    if refresh:
        if not np.all(a["fg_valid"]) or np.any(a["fg_accept"] & (a["fg_count"] == 0)):
            raise ArithmeticError("Invalid foreground update")
        if (a["fg_count"] < 0).any() or (a["fg_count"] > refresh).any():
            raise ArithmeticError("Invalid number of in-support draws")
    with np.load(folder/"seed.npz") as seed:
        for current, proposal in (("x", "y"), ("parts", "raw"), ("z", "proposal")):
            prev = np.concatenate((seed[current][None], a[current][:-1]))
            value = np.where(a["accept"][..., None], a[proposal], prev)
            if refresh:
                trial = a[{"parts": "fg_raw", "x": "fg_y", "z": "fg_z"}[current]]
                if current == "parts":
                    np.testing.assert_allclose(trial[..., 1:3], value[..., 1:3], rtol=0., atol=1.e-9)
                    ratio = (trial-value).sum(-1)+a["fg_ratio"]
                    np.testing.assert_allclose(a["fg_delta"], ratio, rtol=0., atol=1.e-9)
                elif current == "x":
                    np.testing.assert_allclose(trial[..., :9], value[..., :9], rtol=0., atol=1.e-12)
                    scale = .5*np.log(value[..., 9]*value[..., 11]/(trial[..., 9]*trial[..., 11]))
                    np.testing.assert_allclose(a["fg_delta"], scale, rtol=0., atol=1.e-8)
                value = np.where(a["fg_accept"][..., None], trial, value)
            np.testing.assert_allclose(value, a[current], rtol=1.e-13, atol=2.e-12)
        start = np.concatenate((seed["logp"][None], a["logp"][:-1]))
    kinetic = .5*((a["p0"]**2).sum(-1)-(a["p1"]**2).sum(-1))
    trial = a["raw"].sum(-1)+a["ld"]
    np.testing.assert_allclose(a["delta"], trial-start+kinetic, rtol=1.e-10, atol=3.e-10)
    np.testing.assert_allclose(a["prob"], np.exp(np.minimum(0., a["delta"])), rtol=1.e-10, atol=1.e-12)
    final = np.where(a["accept"], trial, start)
    if refresh:
        final = np.where(a["fg_accept"], a["fg_raw"].sum(-1)+a["fg_ld"], final)
    np.testing.assert_allclose(a["logp"], final, rtol=1.e-13, atol=2.e-12)
    n, chains, nc = a["x"].shape
    if chains != cfg["chains"] or nc != len(NAMES):
        raise ValueError("Unexpected chain shape")
    sessions = report["sessions"]
    mask = np.ones(n, dtype=bool)
    for run in sessions:
        start = run["starting_round"]
        # First calls see two XLA input layouts, including the retained state.
        mask[start:start+2] = False
    if not mask.any():
        raise ValueError("Need at least one steady-state round")
    warm = a["stage_s"][mask]
    reference = "reference_workers" in cfg
    source = "Cobaya-CLASS-HMC" if reference else "ABCMB"
    if resolution:
        source += "-" + resolution["reference_level"]
    if cfg.get("evolution", {}).get("method") == "modax.Rodas5P":
        source = "ABCMB-modax"
    stages = (("proposal", "CLASS_and_Cobaya", "unused1", "unused2", "score_check", "correction")
              if reference else STAGES)
    if refresh:
        stages += ("foreground",)
    timing = dict(zip(stages, warm.mean(0).tolist(), strict=True))
    info = dict(
        source=source, samples_per_chain=n, chains=chains,
        transitions=n*chains, acceptance=a["accept"].mean(0).tolist(),
        expected_acceptance=a["prob"].mean(0).tolist(), fallbacks=int(a["fallback"].sum()),
        abs_delta_above_100=int((np.abs(a["delta"])>100.).sum()),
        max_abs_delta=float(np.max(np.abs(a["delta"]))),
        seconds_sampling=float(a["seconds"].sum()), mean_warm_round_s=float(a["seconds"][mask].mean()),
        first_rounds_s=a["seconds"][~mask].tolist(), warm_rounds=int(mask.sum()),
        warm_stage_s={k: v for k, v in timing.items() if not k.startswith("unused")},
        warm_proposals_per_s=float(chains/a["seconds"][mask].mean()),
        session_wall_s=sum(d["wall_s"] for d in sessions),
        device=cfg["device"], peak_MiB=None if reference else max(d["peak_MiB"] for d in sessions),
        integration_steps=cfg["steps"], proposal_order=cfg["order"],
        **resolution,
    )
    if refresh:
        info.update(foreground_acceptance=a["fg_accept"].mean(0).tolist(),
                    foreground_empty=int((a["fg_count"] == 0).sum()),
                    foreground_fallbacks=int(a["fg_fallback"].sum()))
    return a["x"], info


def cpu(folder, count=4):
    """Restore every repeated state before computing time-series diagnostics."""
    samples, rows, rate, runtimes = [], [], [], []
    for index in range(1, count+1):
        file = folder/f"chain_{index}.1.txt"
        with file.open() as f:
            fields = f.readline().lstrip("#").split()
            names = ["weight", *NAMES]
            if not all(fields.count(k) == 1 for k in names):
                raise ValueError("Missing or duplicated Cobaya column")
            data = np.loadtxt(f, usecols=[fields.index(n) for n in names], ndmin=2)
        weights = data[:, 0].astype(int)
        np.testing.assert_array_equal(weights, data[:, 0])
        if not np.isfinite(data).all() or np.any(weights < 1):
            raise ValueError("Invalid MCMC weights")
        full = np.repeat(data[:, 1:], weights, axis=0)
        samples.append(full)
        rows.append(len(data))
        rate.append(len(data)/len(full))
        path = folder/f"runtime_{index}.json"
        if path.exists():
            runtimes.append(read_json(path))
    n = min(map(len, samples))
    info = dict(source="Cobaya-CLASS", samples_per_chain=n, chains=count, accepted_rows=rows,
                acceptance=rate, original_lengths=list(map(len, samples)),
                transitions=sum(map(len, samples)), completed=len(runtimes) == count)
    if len(runtimes) == count:
        info["session_wall_s"] = max(d["seconds"] for d in runtimes)
        info["seconds_by_chain"] = [d["seconds"] for d in runtimes]
    # Use a common prefix of the uncompressed series.
    return np.stack([x[:n] for x in samples], axis=1), info
