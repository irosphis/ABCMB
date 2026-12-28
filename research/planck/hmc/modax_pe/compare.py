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
        launch = row["launch"]
        if "grid" in launch:
            lanes = int(np.prod(launch["grid"]) * np.prod(launch["block"]))
            capacity = launch["multiprocessors"] * launch["threads_per_sm"]
            stats["threads_in_grid"] = lanes
            stats["threads_over_sm_capacity"] = lanes / capacity
        if row.get("attempts") is not None:
            stats["attempts_including_copies"] = int(
                row["attempts"] * launch.get("copies_per_mode", 1)
            )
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


def completion(root, name, report):
    """Distinguish the primary benchmark from an interrupted optional sweep."""
    files = [root.parent / k / f"{name}.exit" for k in ("", "run", "runtime")]
    codes = {int(f.read_text()) for f in files if f.is_file()}
    if len(codes) > 1:
        raise ValueError(f"Conflicting process exits for {name}")
    code = next(iter(codes), None)
    missing = []
    if "scaling" in report:
        missing = [
            f"{kind}_{n}"
            for n in (1, 4, 8)
            for kind in ("value", "dual")
            if f"{kind}_{n}" not in report["scaling"]
        ]
    return dict(
        completed="end" in report and code in (None, 0) and not missing,
        primary_finished="end" in report,
        exit_code=code,
        missing_batch_calls=missing,
    )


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
        if name == "drop" and not d["options"]["drop_frozen"]:
            raise ValueError("The reduced late-time control ran the full hierarchy")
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
            **completion(root, name, d),
            "output_labels": sorted(files),
            "options": d.get("options", d.get("evolution", d.get("settings"))),
        }
        from .lanes import summarize

        for label, info in series.items():
            if "grid" not in info.get("launch", {}):
                continue
            with np.load(file.parent / (label + ".npz"), allow_pickle=False) as samples_at_modes:
                info["loop_layout"] = summarize(
                    samples_at_modes["work"], samples_at_modes["stats"], info["launch"]
                )
        for key in ("reverse", "move_boundaries", "move_saves"):
            if key in d:
                record[key] = d[key]
        if "phase_storage" in d:
            record["phase_storage"] = d["phase_storage"]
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
    # The late hierarchy is compared to a full solve with the identical
    # direction grouping, even when a different grouping wins the sweep.
    extra = ()
    if "drop" in output["methods"]:
        width = output["methods"]["drop"]["options"]["max_directions_per_thread"]
        if width in (1, 2):
            extra = ({1: "solo", 2: "pair"}[width],)
    for baseline in ("upstream", "cuda", "tight", "modax", "capped", "late", "cap32", *extra):
        if baseline not in all_files:
            continue
        ref = all_files[baseline]
        for name, a in all_files.items():
            if name == baseline or (baseline in extra and name != "drop"):
                continue
            if baseline == "cap32" and name != "split32":
                continue
            if baseline == "late" and name not in ("late32", "factors"):
                continue
            shared = [k for k in ("value", "dual") if k in ref and k in a]
            if not shared:
                continue
            change = {k: pair(ref[k], a[k], scales) for k in shared}
            output["pairs"][f"{baseline}_to_{name}"] = change
            if baseline in ("tight", "upstream"):
                print(baseline, name, change[shared[0]]["delta_loglike"])
    if any(root.glob("live*/summary.json")):
        output["live"] = live(root, samples, scales, all_files)
    return output


def live(root, samples, scales, stages):
    """Match direct Planck evaluations with the corresponding serialized controls."""
    result = {"methods": {}, "pairs": {}}
    sources = {}
    names = {1: "solo", 2: "pair", 4: "capped"}
    for path in sorted(root.glob("live*/summary.json")):
        folder = path.parent
        d = json.loads(path.read_text())
        np.testing.assert_array_equal(d["scales"], scales)
        method = d["backend"]
        if method == "modax":
            opt = d["options"]
            method = "drop" if opt["drop_frozen"] else names[opt["max_directions_per_thread"]]
        direct = result["methods"][folder.name] = {
            "label": method,
            "options": d["options"],
            "device": d["device"],
            "setup_s": d["setup_s"],
            "prepare_background_s": d.get("prepare_background_s"),
            "probe_s": d.get("probe_s"),
            "complete": "end" in d,
            "calls": {},
        }
        for key, call in d["calls"].items():
            clock, mode = key.split("_")
            with np.load(folder / (key + ".npz"), allow_pickle=False) as a:
                data = dict(a)
            if not all(np.isfinite(x).all() for x in data.values()):
                raise ArithmeticError("Invalid direct endpoint")
            sources[folder.name, clock, mode] = data
            record = direct["calls"][key] = dict(
                timing=summary(dict(call, evolution=call["total"]), samples),
                steps=call.get("clock_steps"),
                parts=call["parts"],
                last_stages_s=call["last_stages_s"],
            )
            if clock == "native" and mode in stages.get(method, {}):
                record["vs_serialized"] = pair(stages[method][mode], data, scales)
            if mode == "dual":
                record["scaled_smooth_force"] = (data["grad"] * scales).tolist()
    for (name, clock, mode), a in sources.items():

        def check(label, other, source_clock):
            b = sources.get((other, source_clock, mode))
            if b is not None:
                result["pairs"][label] = pair(b, a, scales)

        if clock == "shared":
            check(f"{name}_native_to_shared_{mode}", name, "native")
        if name != "livecuda":
            check(f"livecuda_to_{name}_{clock}_{mode}", "livecuda", clock)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(audit(args.directory), indent=2, allow_nan=False) + "\n")
