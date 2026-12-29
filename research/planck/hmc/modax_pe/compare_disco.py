"""Measure like-for-like batches and attribute differences to the stages actually timed."""

import argparse
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry
from reference.paired_endpoints import contrast

from .compare_forces import forces
from .disco_planck import physical


def records(folder, keys, fields):
    items = []
    for name in keys:
        with np.load(folder / f"{name}.npz", allow_pickle=False) as f:
            items.append({k: f[k] for k in fields})
    data = {k: np.concatenate([b[k] for b in items]) for k in fields}
    if any(not np.isfinite(v).all() for v in data.values()):
        raise ArithmeticError("Nonfinite records in " + str(folder))
    return data


def costs(records, skip):
    if not 0 < skip < len(records):
        raise ValueError("Expected warm records")

    def array(key):
        return np.array([t[key] for t in records[skip:]])

    raw = array("total_s")
    score = array("score_s")
    ode = array("evolution_s")
    if "finish_s" in records[0]:
        inputs = array("prepare_s")
        optics = array("finish_s") - score
    else:
        inputs = np.zeros_like(raw)
        optics = array("projection_s")
    overhead = raw - inputs - ode - optics - score
    if np.any(raw <= score) or np.any(optics <= 0) or np.min(overhead) < -1.0e-6:
        raise ArithmeticError("Invalid synchronized timing")
    timing = {}
    for name, v in (
        ("inputs", inputs),
        ("evolution", ode),
        ("projection", optics),
        ("score", score),
        ("residual", overhead),
        ("theory", raw - score),
        ("total", raw),
    ):
        timing[name] = dict(
            mean_s=float(v.mean()),
            median_s=float(np.median(v)),
            min_s=float(v.min()),
            max_s=float(v.max()),
        )
    return dict(
        timings=timing,
        excluded=[t["total_s"] for t in records[:skip]],
        warm=len(raw),
        points_per_s=float(8 / raw.mean()),
        jax_peak_so_far_MiB=max(r["peak_bytes"] for r in records) / 2**20,
    )


def check(reference, other):
    for key in (
        "device",
        "jax",
        "names",
        "scales",
        "input_sha256",
        "rounds",
        "batch",
        "components",
        "lens_reconstruction",
    ):
        if reference[key] != other[key]:
            raise ValueError("Mismatched " + key)
    for k in ("modax-solvers", "numba-enzyme-cuda"):
        if reference["packages"][k] != other["packages"][k]:
            raise ValueError("Mismatched " + k)


def pair(log, points, scores, fields):
    names = log["names"]
    scale = np.array(log["scales"])
    x = points.reshape(-1, 4, len(names))
    scatter = (points - points.mean(0)) / np.sqrt(len(points) - 1)
    changes = {}
    for key, data in fields.items():
        if key == "disco":
            continue
        diff = data["c"] - fields["disco"]["c"]
        ell = np.arange(2509)
        delta = diff * ell * (ell + 1) / (2 * np.pi)
        np.testing.assert_allclose(
            data["parts"][:, 3], fields["disco"]["parts"][:, 3], rtol=0, atol=1.0e-9
        )
        entry = changes[key + "_to_disco"] = dict(
            max_abs_Dl_uK2=np.max(np.abs(delta), axis=(0, 2)).tolist(),
            shift=contrast(x, scores[key], scores["disco"], names),
        )
        for label, force in (
            ("smooth", lambda t: t["grad"]),
            ("guided", lambda t: t["grad"] + t["secant"]),
        ):
            entry[label] = forces(force(data), force(fields["disco"]), scale, scatter)
    return changes


def report(folder, skip=2, *, double_only=False):
    trace = telemetry(folder / "gpu_samples.csv")
    paths = dict(
        double=folder / "forcesdouble", single=folder / "forcessingle", disco=folder / "disco"
    )
    if double_only:
        del paths["single"]
    tested = [name for name in paths if name != "disco"]
    logs = {k: json.loads((d / "summary.json").read_text()) for k, d in paths.items()}
    ref = logs["disco"]
    if (
        ref["kernel"]["max_step"] is not None
        or ref["batch"] != 8
        or ref["lens_reconstruction"]
        or ref["precision"] != "single"
        or len(ref["names"]) != 27
    ):
        raise ValueError("Unexpected DISCO settings")
    control = logs["double"]
    sessions = {}
    for k, meta in logs.items():
        check(ref, meta)
        span = trace[(trace[:, 0] >= meta["start"]) & (trace[:, 0] <= meta["end"])]
        sessions[k] = dict(
            wall_s=meta["end"] - meta["start"],
            max_gap_s=float(np.max(np.diff(span[:, 0]))),
            board_MiB=float(span[:, 1].max()),
        )
    timing, values, skies, terms = {}, {}, {}, {}
    reference_rows = None
    for kind in ("value", "dual"):
        size = len(ref["calls"][kind])
        if kind == "dual" and size != len(ref["rounds"]) // 2:
            raise ValueError("Incomplete derivative record")
        use = ["rows", "recorded", "parts", "c"]
        if kind == "dual":
            use += ["grad", "secant"]
        base = records(
            paths["disco"],
            [f"{kind}_{i:03d}" for i in range(size)],
            [*use, "point", *(["dirs"] if kind == "dual" else [])],
        )
        if base["rows"].shape != (8 * size, 27):
            raise ValueError("Wrong cosmology count")
        # Directions have their own leading coordinate axis. The saved files concatenate it here.
        if kind == "dual":
            base["dirs"] = base["dirs"].reshape(size, 6, 8, 6).swapaxes(0, 1).reshape(6, -1, 6)
        info = timing[kind] = {"disco": costs(ref["calls"][kind], skip)}
        inputs = {"disco": base}
        for p in tested:
            for optics in ("full", "mixed"):
                key = p + "_" + optics
                prefix = ("value_" if kind == "value" else "") + optics
                tags = [f"{prefix}_{i:03d}" for i in range(size)]
                log = logs[p]["forwards" if kind == "value" else "calls"]
                series = [log[k] for k in tags]
                info[key] = costs(series, skip)
                additions = ["z_reion"] + (["dz_reion"] if kind == "dual" else [])
                alt = inputs[key] = records(paths[p], tags, [*use, *additions])
                for col in ("rows", "recorded"):
                    np.testing.assert_array_equal(alt[col], base[col])
                if kind == "dual":
                    physical_x, dirs = physical(alt["rows"], alt["z_reion"], alt["dz_reion"])
                    np.testing.assert_allclose(physical_x, base["point"], rtol=1e-10, atol=1e-10)
                    np.testing.assert_allclose(dirs, base["dirs"], rtol=1e-10, atol=1e-10)
                else:
                    np.testing.assert_allclose(
                        alt["z_reion"], base["point"][:, 3], atol=1e-8, rtol=1e-9
                    )
                info[key]["ratio_to_disco"] = {
                    stage: info[key]["timings"][stage]["mean_s"]
                    / info["disco"]["timings"][stage]["mean_s"]
                    for stage in ("evolution", "projection", "theory", "total")
                }
        if kind == "value":
            values = inputs
        else:
            reference_rows = base["rows"]
            skies = inputs
            for key, group in inputs.items():
                v = values[key]
                np.testing.assert_array_equal(v["rows"], group["rows"][: len(v["rows"])])
                diff = group["parts"][: len(v["rows"])] - v["parts"]
                info[key]["max_value_to_joint_loglike"] = float(np.max(abs(diff[:, :3].sum(1))))
                info[key]["changed_lowE"] = int(np.count_nonzero(abs(diff[:, 2]) > 1.0e-9))
                terms[key] = (group["parts"][:, :3] - group["recorded"]).reshape(-1, 4, 3)
    changes = pair(ref, reference_rows, terms, skies)
    grid = ref.get("common_grid", {})
    common = {}
    if grid:
        if grid["wave_sha256"] != control["wave_sha256"] or grid["modes"] != 200:
            raise ValueError("Shared wave inputs differ")
        for kind in ("value", "dual"):
            if kind not in grid:
                continue
            n = len(grid[kind])
            cost = float(np.mean(grid[kind][skip:]))
            common[kind] = dict(disco_mean_s=cost, warm=n - skip)
            for method in tested:
                logs_p = logs[method]
                source, prefix = ("calls", "full") if kind == "dual" else ("forwards", "value_full")
                seq = [logs_p[source][f"{prefix}_{i:03d}"]["evolution_s"] for i in range(skip, n)]
                common[kind][method + "_mean_s"] = float(np.mean(seq))
                common[kind][method + "_over_disco"] = float(np.mean(seq) / cost)
    return dict(
        sessions=sessions,
        batch=8,
        points=len(reference_rows),
        names=ref["names"],
        warmup=skip,
        stages=timing,
        changes=changes,
        common_waves=common,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--double-only", action="store_true")
    args = p.parse_args()
    result = report(args.folder, double_only=args.double_only)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for kind, rows in result["stages"].items():
        for name, d in rows.items():
            print(
                kind,
                name,
                round(d["timings"]["total"]["mean_s"], 5),
                round(d.get("ratio_to_disco", {}).get("total", 1), 3),
            )
