"""Matched precision effects on Planck spectra, derivatives and posterior reweighting."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from reference.cost import telemetry
from reference.paired_endpoints import contrast


def common_options(recorded):
    """State the behavior of earlier binaries before these opt-in features existed.

    The old log-time reader used no packed windows, no phase-specific
    direction budget, no early reduction and no silent columns. Never mask
    a recorded setting, or infer common values for other missing fields.
    """
    legacy = dict(
        save_windows=[],
        early_system=False,
        sensitivity_budget=0,
        quiet_prefix=[],
        time_axis="log",
        normalize_growth=False,
    )
    return {**legacy, **{k: v for k, v in recorded.items() if k not in ("split_quotients", "lu")}}


def read(folder, mode, log):
    number = log["completed"]
    if set(log["calls"]) != {f"{k}_{i:03d}" for k in ("full", "mixed") for i in range(number)}:
        raise ValueError("Incomplete call records")
    arrays, costs = [], []
    for i in range(number):
        key = f"{mode}_{i:03d}"
        with np.load(folder / (key + ".npz"), allow_pickle=False) as z:
            arrays.append(dict(z))
        costs.append(log["calls"][key])
    if number < 6 or len(log["rounds"]) != 2 * number or log["batch"] != 8:
        raise ValueError("Incomplete round sequence")
    sizes = {
        "rows": (27,),
        "recorded": (3,),
        "parts": (4,),
        "grad": (27,),
        "secant": (27,),
        "bins": (28,),
        "c": (4, 2509),
        "stats": (200, 4),
    }
    data = {}
    for key, suffix in sizes.items():
        v = np.stack([group[key] for group in arrays])
        if v.shape != (number, 8, *suffix) or not np.isfinite(v).all():
            raise ValueError("Incomplete " + key)
        data[key] = v.reshape(-1, *suffix)
    if sha256(data["rows"].tobytes()).hexdigest() != log["input_sha256"]:
        raise ValueError("Changed input rows")
    stats = data["stats"]
    if np.any(stats[..., 0]) or np.any(stats[..., 3] != 500) or np.any(data["c"][..., :2]):
        raise ArithmeticError("Failed mode or unexpected multipole origin")
    np.testing.assert_array_equal(
        stats[..., 1].reshape(number, -1).sum(1), [c["attempts"] for c in costs]
    )
    np.testing.assert_array_equal(
        stats[..., 2].reshape(number, -1).sum(1), [c["rejected"] for c in costs]
    )
    first = []
    for i in (0, 4):
        with np.load(folder / f"columns_{mode}_{i}.npz", allow_pickle=False) as z:
            first.append(z["jac"])
    data["jac"] = np.concatenate(first, axis=1)
    if data["jac"].shape != (6, 8, 4, 2509) or not np.isfinite(data["jac"]).all():
        raise ArithmeticError("Incomplete spectral columns")
    keys = ("total_s", "prepare_s", "evolution_s", "finish_s")
    timing = {
        "first_s": costs[0]["total_s"],
        "warm": len(costs) - 1,
        "median": {key: float(np.median([t[key] for t in costs[1:]])) for key in keys},
        "mean_s": float(np.mean([t["total_s"] for t in costs[1:]])),
        "peak_jax_MiB": max(c["peak_bytes"] for c in costs) / 2**20,
        "attempts": int(stats[..., 1].sum()),
        "rejections": int(stats[..., 2].sum()),
    }
    return data, timing


def summary(values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ArithmeticError("Invalid statistic")
    return dict(
        median=float(np.median(values)),
        p95=float(np.quantile(values, 0.95)),
        max=float(values.max()),
        rms=float(np.sqrt(np.mean(values**2))),
    )


def forces(a, b, scales, scatter):
    """Local shift of the linearized log probability under an empirical posterior displacement."""
    diff = b - a
    ref = np.linalg.norm(a[:, :6] * scales[:6], axis=1)
    if np.any(ref <= 0):
        raise ValueError("Zero cosmological reference gradient")
    return dict(
        relative_cosmology=summary(np.linalg.norm(diff[:, :6] * scales[:6], axis=1) / ref),
        abs_nuisance=summary(np.max(np.abs(diff[:, 6:] * scales[6:]), axis=1)),
        displacement=summary(np.linalg.norm(diff @ scatter.T, axis=1)),
        per_coordinate_max=np.max(np.abs(diff) * scales, axis=0).tolist(),
    )


def compare(a, b, names, scales):
    for k in ("rows", "recorded"):
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_allclose(a["parts"][:, 3], b["parts"][:, 3], atol=1e-10, rtol=0)
    x = a["rows"]
    scatter = (x - x.mean(0)) / np.sqrt(len(x) - 1)
    offset = [(v["parts"][:, :3] - v["recorded"]).reshape(-1, 4, 3) for v in (a, b)]
    estimate = contrast(x.reshape(-1, 4, 27), *offset, names)
    ell = np.arange(2509)
    delta = (b["c"] - a["c"]) * ell * (ell + 1) / (2 * np.pi)
    ja, jb = (v["jac"][:, :, (0, 1, 3), 2:] for v in (a, b))
    norms = np.linalg.norm(ja, axis=-1)
    if (norms <= 0).any():
        raise ArithmeticError("Zero reference spectral derivative")
    changed = np.abs(b["bins"] - a["bins"])
    if (
        (np.max(changed, axis=1) == 0) & (np.abs(b["parts"][:, 2] - a["parts"][:, 2]) > 1e-9)
    ).any():
        raise ArithmeticError("Unexplained change in the lowE value")
    return dict(
        reweighting=estimate,
        changed_rows=int(np.any(changed, axis=1).sum()),
        changed_bins=int(np.count_nonzero(changed)),
        largest_jump=int(changed.max()),
        max_abs_Dl_uK2=np.max(np.abs(delta), axis=(0, 2)).tolist(),
        first_eight_max_relative_jacobian=np.max(
            np.linalg.norm(jb - ja, axis=-1) / norms, axis=1
        ).tolist(),
        smooth=forces(a["grad"], b["grad"], scales, scatter),
        guided=forces(a["grad"] + a["secant"], b["grad"] + b["secant"], scales, scatter),
    )


def analyze(path):
    samples = telemetry(path / "gpu_samples.csv")
    timings, rows, sessions = {}, {}, {}
    keys = (
        "names",
        "scales",
        "rounds",
        "input_sha256",
        "wave_sha256",
        "packages",
        "kernel",
        "projection",
        "device",
    )
    reference = None
    for precision in ("double", "single"):
        folder = path / ("forces" + precision)
        log = json.loads((folder / "summary.json").read_text())
        if (
            log["name"] != precision
            or log["lens_reconstruction"]
            or log["components"] != ["Plik", "Commander", "SimAll", "prior"]
            or log["options"]["split_quotients"] != (precision == "single")
            or log["options"]["lu"] != ("fp32" if precision == "single" else "fp64")
            or log["kernel"]["max_step"] != 0.03
        ):
            raise ValueError("Unexpected physical or precision settings")
        meta = {k: log[k] for k in keys}
        meta["common_options"] = common_options(log["options"])
        if reference is not None and reference != meta:
            raise ValueError("Unmatched precision experiment")
        reference = meta
        span = samples[(samples[:, 0] >= log["start"]) & (samples[:, 0] <= log["end"])]
        sessions[precision] = dict(
            wall_s=log["end"] - log["start"],
            board_MiB=float(span[:, 1].max()),
            max_gap_s=float(np.max(np.diff(span[:, 0]))),
            layout=log["layout"],
        )
        for mode in ("full", "mixed"):
            name = precision + "_" + mode
            rows[name], timings[name] = read(folder, mode, log)
        np.testing.assert_array_equal(
            rows[precision + "_full"]["stats"], rows[precision + "_mixed"]["stats"]
        )
    pairs = {}
    for left, right in (
        ("double_full", "double_mixed"),
        ("single_full", "single_mixed"),
        ("double_full", "single_full"),
        ("double_mixed", "single_mixed"),
        ("double_full", "single_mixed"),
    ):
        pair = compare(rows[left], rows[right], reference["names"], np.array(reference["scales"]))
        pair["warm_ratio"] = (
            timings[left]["median"]["total_s"] / timings[right]["median"]["total_s"]
        )
        pairs[left + "_to_" + right] = pair
    return dict(shared=reference, sessions=sessions, times=timings, comparisons=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = analyze(args.path)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for name, r in results["comparisons"].items():
        print(
            name,
            r["warm_ratio"],
            r["reweighting"]["centered_rms"],
            r["changed_rows"],
            r["smooth"]["displacement"]["p95"],
        )
