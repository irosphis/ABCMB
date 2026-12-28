"""Paired accuracy, wall time and device memory from the ABCMB backend suite."""

import argparse
import json
from pathlib import Path

import numpy as np

from reference.cost import telemetry

from .measure import SCALES

ELL = np.arange(2509)
WEIGHT = ELL * (ELL + 1) / (2.0 * np.pi)


def relative(delta, base):
    # A derivative can vanish. Report absolute errors and leave the ratio absent.
    den = np.linalg.norm(base, axis=-1)
    num = np.linalg.norm(delta, axis=-1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), None).tolist()


def spectra(a, b):
    change = (b - a) * WEIGHT
    return {
        "max_abs_Dl": np.max(np.abs(change), axis=-1).tolist(),
        "ell_at_max": np.argmax(np.abs(change), axis=-1).tolist(),
        "rms_Dl": np.sqrt(np.mean(change[..., 2:] ** 2, axis=-1)).tolist(),
        "relative_l2_Dl": relative(change, a * WEIGHT),
    }


def pair(base, alt, scales):
    np.testing.assert_array_equal(base["rows"], alt["rows"])
    delta = alt["parts"] - base["parts"]
    np.testing.assert_allclose(delta[:, 3], 0, atol=1.0e-10, rtol=0.0)
    stats = {
        "delta_components": delta.tolist(),
        "delta_loglike": delta[:, :3].sum(-1).tolist(),
        "sky": spectra(base["c"], alt["c"]),
    }
    if "grad" in base and "grad" in alt:
        from forward.force_shift import split

        from .bands import high_ell

        pieces = split(base, alt, scales)
        stats["plik"] = high_ell(base, alt, scales)
        stats["scaled_smooth_force"] = {k: v.tolist() for k, v in pieces.items()}
        stats["sky_JVP"] = spectra(base["jac"], alt["jac"])
    return stats


def finite(files, scales):
    center = files["dual"]
    pos = center["rows"][0]
    estimates = []
    for key, v in sorted(files.items()):
        if not key.startswith("fd_"):
            continue
        _, d, _ = key.split("_")
        d = int(d)
        lo = v["rows"][1]
        hi = v["rows"][0]
        np.testing.assert_array_equal(np.flatnonzero(hi != lo), [d])
        np.testing.assert_allclose(0.5 * (lo + hi), pos, rtol=1.0e-12, atol=1.0e-14)
        width = hi[d] - lo[d]
        delta = np.diff(v["parts"][::-1], axis=0)[0]
        num = (v["c"][0] - v["c"][1]) / width
        theory = center["jac"][d, 0]
        score_fn = (delta[0] + delta[1] + delta[3]) / width
        force = center["grad"][0, d]
        first = np.sum(center["gc"][0] * num) + center["gx"][0, d]
        estimates.append(
            {
                "key": key,
                "direction": d,
                "h": float(width / 2),
                "delta_lowE": float(delta[2]),
                "gradient": float(force),
                "centered": float(score_fn),
                "scaled_gradient_error": float((score_fn - force) * scales[d]),
                "scaled_spectral_term": float((first - force) * scales[d]),
                "scaled_score_curvature": float((score_fn - first) * scales[d]),
                "spectral": spectra(theory, num),
            }
        )
    return estimates


def summary(row, samples):
    evolution = row["evolution"]
    t = samples[(samples[:, 0] >= evolution["start"]) & (samples[:, 0] <= evolution["end"])]
    stats = {
        "first_s": evolution["first_s"],
        "warm_s": evolution["warm_s"],
        "median_s": evolution.get("median_s"),
        "jax_peak_so_far_MiB": (
            evolution["peak_bytes"] / 2**20 if evolution["peak_bytes"] is not None else None
        ),
        "board_peak_sample_MiB": float(t[:, 1].max()) if len(t) else None,
        "board_samples": len(t),
        "attempts": row.get("attempts"),
        "rejected": row.get("rejected"),
        "invalid": row.get("invalid", []),
    }
    if "launch" in row:
        stats["launch"] = row["launch"]
    if "encode" in row:
        stats["encode_s"] = row["encode"].get("median_s")
    return stats


def read(folder, name):
    files = {}
    for path in sorted(folder.glob(f"{name}_*.npz")):
        with np.load(path, allow_pickle=False) as f:
            v = dict(f)
        if not all(np.all(np.isfinite(x)) for x in v.values()):
            raise ValueError(f"Invalid score {path.name}")
        files[path.stem[len(name) + 1 :]] = v
    return files


def audit(root):
    folder = root / "score"
    meta = json.loads((folder / "summary.json").read_text())
    samples = telemetry(root / "gpu_samples.csv")
    scales = np.array(meta["scales"])
    np.testing.assert_array_equal(scales[:4], SCALES)
    output = {
        "device": meta["device"],
        "parameters": meta["parameters"],
        "scales": scales.tolist(),
        "components": meta["components"],
        "spectrum_order": ["TT", "EE", "BB", "TE"],
        "sky_units": "D_l in microkelvin squared",
        "lowE_in_force": False,
        "batch": 2,
        "methods": {},
        "pairs": {},
        "telemetry_max_gap_s": float(np.diff(samples[:, 0]).max()),
    }
    all_files = {}
    for file in sorted(root.glob("*/summary.json")):
        d = json.loads(file.read_text())
        if "wave_sha256" not in d:
            continue
        name = file.parent.name
        if d["device"] != meta["device"] or d["name"] != name:
            raise RuntimeError(f"Unexpected backend {name}")
        files = read(folder, name)
        all_files[name] = files
        series = {
            k: summary(v, samples)
            for k, v in d["calls"].items()
            if k in ("value", "dual") and "evolution" in v
        }
        record = output["methods"][name] = {
            "measurements": series,
            "kernels": d.get("kernel"),
            "jax": d["jax"],
            "completed": "end" in d,
            "output_labels": sorted(files),
        }
        if "scaling" in d:
            sizes = record["scaling"] = {}
            for key, v in d["scaling"].items():
                if key == "stop":
                    sizes[key] = v
                    continue
                sizes[key] = dict(v, **summary({"evolution": v, **v}, samples))
        if "held_rsa" in d:
            record["held_rsa"] = {
                k: dict(v, **meta.get("held_rsa", {}).get(name, {}).get(k, {}))
                for k, v in d["held_rsa"].items()
            }
        if "value" in files:
            record["parts"] = files["value"]["parts"].tolist()
        if "dual" in files:
            dual = files["dual"]
            record["scaled_smooth_force"] = (dual["grad"] * scales).tolist()
            record["finite_differences"] = finite(files, scales)
            if "value" in files:
                record["value_to_joint"] = pair(files["value"], dual, scales)
            if all(mode in series and series[mode]["median_s"] for mode in ("value", "dual")):
                record["joint_over_value"] = (
                    series["dual"]["median_s"] / series["value"]["median_s"]
                )
        print(name, {k: v["median_s"] for k, v in series.items()}, len(files))
    for baseline in ("upstream", "cuda", "tight", "modax", "capped"):
        if baseline not in all_files:
            continue
        ref = all_files[baseline]
        for name, a in all_files.items():
            if name == baseline:
                continue
            shared = [k for k in ("value", "dual") if k in ref and k in a]
            if not shared:
                continue
            change = {k: pair(ref[k], a[k], scales) for k in shared}
            output["pairs"][f"{baseline}_to_{name}"] = change
            if baseline in ("tight", "upstream"):
                print(baseline, name, change[shared[0]]["delta_loglike"])
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(audit(args.directory), indent=2, allow_nan=False) + "\n")
