"""Separate physical work, algebra, scheduling and approximation changes in the end-to-end runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry
from reference.paired_endpoints import contrast

from .compare_disco import costs, records
from .compare_forces import forces


def timing(stage):
    rows = stage["records"]
    series = (
        "host",
        "device",
        "transfer",
        "evolution",
        "projection",
        "score",
        "wait",
        "interval",
        "audit",
    )
    numbers = {s: np.array([r[s + "_s"] for r in rows]) for s in series}
    elapsed = stage["wall_s"]
    if elapsed < numbers["interval"].sum() - 1.0e-5 or np.min(numbers["wait"]) < 0:
        raise ArithmeticError("Inconsistent synchronized intervals")
    for a, b in zip(rows[:-1], rows[1:], strict=True):
        if b["host_begin"] < a["host_end"] or b["gpu_begin"] < a["gpu_end"]:
            raise ArithmeticError("Reordering inside a pipeline stage")
    overlap = sum(
        max(0.0, min(a["gpu_end"], b["host_end"]) - max(a["gpu_begin"], b["host_begin"]))
        for a, b in zip(rows[:-1], rows[1:], strict=True)
    )
    return dict(
        batches=len(rows),
        wall_s=elapsed,
        seconds_per_batch=elapsed / len(rows),
        rows_per_second=8 * len(rows) / elapsed,
        means={k: float(v.mean()) for k, v in numbers.items()},
        overlap_s=overlap,
        overlapped_fraction=float(overlap / sum(numbers["host"])),
        peak_MiB=max(r["peak_bytes"] for r in rows) / 2**20,
        fallback_phases=int(sum(sum(r["fallback"]) for r in rows)),
    )


def signals(ref, cand, scales, names):
    for key in ("rows", "recorded"):
        np.testing.assert_array_equal(ref[key], cand[key])
    delta = cand["c"] - ref["c"]
    ell = np.arange(2509)
    x = ref["rows"]

    def parts(a):
        return (a["parts"][:, :3] - a["recorded"]).reshape(-1, 4, 3)

    np.testing.assert_allclose(ref["parts"][:, 3], cand["parts"][:, 3], atol=1.0e-8, rtol=0)
    out = dict(
        max_abs_Dl_uK2=np.max(abs(delta) * ell * (ell + 1) / (2 * np.pi), axis=(0, 2)).tolist(),
        delta=contrast(x.reshape(-1, 4, 27), parts(ref), parts(cand), names),
    )
    if "stats" in ref:
        out["changed_mode_counters"] = int(np.any(ref["stats"] != cand["stats"], axis=-1).sum())
    if "grad" in ref:
        scatter = (x - x.mean(0)) / np.sqrt(len(x) - 1)
        out["smooth"] = forces(ref["grad"], cand["grad"], scales, scatter)
        out["guided"] = forces(
            ref["grad"] + ref["secant"], cand["grad"] + cand["secant"], scales, scatter
        )
    return out


def regime_summary(trace, *, dynamics=False, affine=False, ordering=False):
    """Aggregate only synchronized warm solves, keeping the actual row pairing."""
    from .regime_cost import order

    keys = ("early", "quiet", "radiation") if dynamics else ("union", "early", "budget")
    if ordering:
        keys = ("native", "directed", "window", "combined")
        initial = trace["settings"]["native"]
        if "slots" in trace["settings"]:
            keys += ("slots", "together")
        if set(trace["settings"]) != set(keys):
            raise ValueError("Incomplete ordering comparison")
        for key in keys:
            expected = dict(
                initial,
                directed_control=key in ("directed", "combined", "together"),
                window_control=key in ("window", "combined", "together"),
            )
            if "storage_control" in initial or "slots" in keys:
                expected["storage_control"] = key in ("slots", "together")
            if trace["settings"][key] != expected or affine or dynamics:
                raise ValueError("Only LU ordering, tangent prefix and stage storage may differ")
    if affine:
        keys = ("coloured", "direct")
        left, right = (dict(trace["settings"][key]) for key in keys)
        if (left.pop("colour_control"), right.pop("colour_control")) != (
            True,
            False,
        ) or left != right:
            raise ValueError("Expected identical settings apart from the Jacobian")
        if "rolled" in trace["settings"]:
            keys += ("rolled",)
            loop = dict(trace["settings"]["rolled"])
            if "coupled" in trace["settings"]:
                keys += ("coupled",)
                if not loop["early_system"] or not loop["nested_control"]:
                    raise ValueError("Missing the nested response control")
                loop["nested_control"] = False
                if "fields" in trace["settings"]:
                    keys += ("fields",)
                    if loop.get("repeat_control", True) or trace["settings"]["fields"] != loop:
                        raise ValueError("Expected matching stage fields")
                coupled = {**loop, "repeat_control": True} if "fields" in keys else loop
                if trace["settings"]["coupled"] != coupled:
                    raise ValueError("Expected matching stage loops")
                if "full_saves" in trace["settings"]:
                    keys += ("full_saves",)
                    if loop.get("full_saves_control", True) or trace["settings"]["full_saves"] != {
                        **coupled,
                        "full_saves_control": True,
                    }:
                        raise ValueError("Expected one dense-output control")
            if "window" in trace["settings"]:
                keys += ("window",)
                if (
                    "fields" not in keys
                    or loop.get("window_control", True)
                    or trace["settings"]["window"] != {**loop, "window_control": True}
                ):
                    raise ValueError("Expected a tagged source-window comparison")
            if right["stage_loop"] or loop != {
                **trace["settings"]["direct"],
                "stage_loop": True,
                "fused": False,
            }:
                raise ValueError("Expected identical settings apart from the stage loop")
    runs = trace["runs"]
    if len(runs) != 6 or not trace["start"] < trace["end"]:
        raise ValueError("Incomplete hierarchy profile")
    if any(set(r) != set(keys) for r in runs):
        raise ValueError("Missing hierarchy or repeat")
    output = dict(
        elapsed_s=trace["end"] - trace["start"],
        order=[order(i, keys) for i in range(len(runs))],
        arms={},
    )
    for key in keys:
        values = [r[key] for r in runs]
        t = np.asarray([row["s"] for row in values])
        if not np.isfinite(t).all() or np.any(t <= 0):
            raise ArithmeticError("Invalid evolution time")
        attempts = np.asarray([row["attempts"] for row in values])
        counts = np.asarray([row["phase_counts"] for row in values])
        if counts.shape[:2] != (6, 4) or not np.array_equal(attempts, counts[:, :, :2].sum((1, 2))):
            raise ArithmeticError("Adaptive counts do not match the recorded work")
        other = "early" if dynamics or key == "budget" else "union"
        if affine:
            other = "coupled" if key in ("full_saves", "fields") else "coloured"
        if affine and key == "window":
            other = "fields"
        if ordering:
            other = {"combined": "window", "together": "combined"}.get(key, "native")
        ratio = np.asarray([r[other]["s"] for r in runs]) / t
        output["arms"][key] = dict(
            cold_s=trace["warmup"][key]["evolution_s"],
            mean_s=float(np.mean(t)),
            median_s=float(np.median(t)),
            warm_s=t.tolist(),
            paired_against=other,
            paired_median_speedup=float(np.median(ratio)),
            paired_range=[float(ratio.min()), float(ratio.max())],
            resources=trace["resources"][key],
            max_force_relative=max(v["max_force_relative"] for v in values),
            max_spectrum_derivative_relative=max(
                v["max_spectrum_derivative_relative"] for v in values
            ),
            max_loglike_change=max(v["max_loglike_change"] for v in values),
            lowE_changes=sum(v["lowE_changes"] for v in values),
            changed_mode_counters=sum(v["counter_changes"] for v in values),
            physical_attempts=int(attempts.sum()),
            phase_counts=counts.sum(0).tolist(),
        )
        if any("skipped" in r for r in values):
            skip = np.asarray([r["skipped"] for r in values])
            if skip.shape != counts.shape[:2] or np.any(skip < 0) or np.any(skip > counts[..., 2]):
                raise ArithmeticError("Impossible elided work count")
            output["arms"][key].update(
                skipped_per_phase=skip.sum(0).tolist(),
                avoided_copies=int(skip.sum()),
                elision_fraction=float(skip.sum() / (4 * attempts.sum())),
            )
    return output


def report(out, baseline, mode, *, main_only=False, completed_probes=False):
    folder = out / ("pipeline" + mode)
    d = json.loads((folder / "summary.json").read_text())
    trace = telemetry(out / "gpu_samples.csv")
    # An optional probe can fail after the paired main run was persisted.
    # Index the final timestamp only if that was the only one recorded.
    if main_only:
        end = d["calls"]["dual"]["overlap"]["end"]
    else:
        end = d["pipeline_end"] if "pipeline_end" in d else d["end"]
    span = trace[(trace[:, 0] >= d["start"]) & (trace[:, 0] <= end)]
    modes = [mode] if mode == "double" else ["single", "double"]
    dirs = {m: baseline / ("forces" + m) for m in modes}
    if (out / "disco/summary.json").exists():
        dirs["disco"] = out / "disco"
    elif (baseline / "disco/summary.json").exists():
        dirs["disco"] = baseline / "disco"
    controls = {m: json.loads((path / "summary.json").read_text()) for m, path in dirs.items()}
    for k in (
        "device",
        "jax",
        "batch",
        "names",
        "scales",
        "components",
        "lens_reconstruction",
        "wave_sha256",
        "atomic_rates",
    ):
        for m, b in controls.items():
            if m == "disco" and k in ("atomic_rates", "wave_sha256"):
                continue
            if b[k] != d[k]:
                raise ValueError("Different physical/solver convention " + k)
    if d["batch"] != 8 or d["lens_reconstruction"]:
        raise ValueError("Unexpected data selection")
    scales = np.asarray(d["scales"])
    total = len(d["rounds"]) // 2
    if total < 6 or total % 2:
        raise ValueError("Expected at least six pairs of rounds, with an even count")
    ans = dict(
        peak_board_MiB=float(span[:, 1].max()),
        telemetry_gap_s=float(np.max(np.diff(span[:, 0]))),
        wall_s=end - d["start"],
        stages={},
        worker_finished="end" in d,
        main_only=main_only,
    )
    if "disco" in dirs:
        ans["disco_same_run"] = dirs["disco"] == out / "disco"
        if ans["disco_same_run"] and controls["disco"]["input_sha256"] != d["input_sha256"]:
            raise ValueError("DISCO must use exactly the same cosmologies")
    for label in ["value", "dual"]:
        log = d["calls"][label]
        if not log["identical"] or any(
            len(log[arm]["records"]) != total for arm in ("serial", "overlap")
        ):
            raise ValueError("Incomplete pipeline comparison")
        entry = ans["stages"][label] = {k: timing(log[k]) for k in ("first", "serial", "overlap")}
        entry["throughput_ratio"] = entry["serial"]["wall_s"] / entry["overlap"]["wall_s"]
        entry["comparisons"] = {}
        dual = label == "dual"
        keys = ["c", "parts", "recorded", "rows"] + (["grad", "secant"] if dual else [])
        cand = records(folder, [f"{label}_{i:03d}" for i in range(total)], keys + ["stats"])
        if np.any(cand["stats"][..., 0]) or not np.all(cand["stats"][..., 3] == 500):
            raise ArithmeticError("Incomplete physical evaluation")
        if not dual:
            value = cand
        else:
            delta = cand["parts"][:, :3] - value["parts"][:, :3]
            entry["max_primal_discrepancy"] = float(np.max(abs(delta.sum(1))))
            entry["primal_changed_simall"] = int(np.sum(abs(delta[:, 2]) > 1.0e-9))
        if "integrated" in log and not main_only:
            from .integrated_report import summarize as integrated_summary

            entry["integrated"] = integrated_summary(
                log["integrated"], entry["overlap"], folder, label, cand, scales
            )
        for m, b in controls.items():
            disco = m == "disco"
            for variant in ("disco",) if disco else ("full", "mixed", "linear"):
                if disco:
                    prefix = label
                    logs = b["calls"][label][:total]
                else:
                    fixed = variant == "linear"
                    prefix = (label + "_" if fixed else "" if dual else "value_") + variant
                    calls = b["factored" if fixed else "calls" if dual else "forwards"]
                    logs = [calls[f"{prefix}_{i:03d}"] for i in range(total)]
                ref = records(
                    dirs[m],
                    [f"{prefix}_{i:03d}" for i in range(total)],
                    keys + ([] if disco else ["stats"]),
                )
                key = m if disco else m + "_" + variant
                info = signals(ref, cand, scales, d["names"])
                means = costs(logs, 2)["timings"]
                info["baseline_s"] = {k: a["mean_s"] for k, a in means.items()}
                info["relative_time"] = {
                    k: entry[k]["seconds_per_batch"] / means["total"]["mean_s"]
                    for k in ("serial", "overlap")
                }
                if "integrated" in entry:
                    info["relative_time"]["integrated"] = (
                        entry["integrated"]["seconds_per_batch"] / means["total"]["mean_s"]
                    )
                if dual:
                    tag = "" if disco else variant + "_"

                    def columns(path, tag):
                        with (
                            np.load(path / f"columns_{tag}0.npz") as f,
                            np.load(path / f"columns_{tag}4.npz") as g,
                        ):
                            return np.concatenate((f["jac"], g["jac"]), axis=1)

                    a = columns(dirs[m], tag)
                    diff = columns(folder, "") - a
                    for kind, factor in (
                        ("C", 1.0),
                        ("D", np.arange(2509) * (np.arange(2509) + 1) / (2 * np.pi)),
                    ):

                        def norm(field):
                            return np.linalg.norm((field * factor).reshape(6, 8, -1), axis=-1)

                        info["max_relative_jacobian_" + kind] = float(np.max(norm(diff) / norm(a)))
                entry["comparisons"][key] = info
    if main_only:
        return ans
    if completed_probes:
        probes = (
            "regimes",
            "jacobians",
            "ordering",
            "dynamics",
            "source_tiles",
            "tail_work",
            "optical_work",
        )
        incomplete = [k for k in probes if k in d and "end" not in d[k]]
        ans["incomplete_probes"] = incomplete
        ans["has_process_end"] = "end" in d
        d = {k: v for k, v in d.items() if k not in incomplete}
    for source, tag, name in (
        ("regimes", "regime", "hierarchy"),
        ("jacobians", "jacobians", "jacobians"),
        ("ordering", "ordering", "ordering"),
        ("dynamics", "dynamics", "dynamics"),
    ):
        if source not in d:
            continue
        regimes = d[source]
        result = ans[name] = regime_summary(
            regimes,
            dynamics=source == "dynamics",
            affine=source == "jacobians",
            ordering=source == "ordering",
        )
        samples = trace[(trace[:, 0] >= regimes["start"]) & (trace[:, 0] <= regimes["end"])]
        result["peak_board_MiB"] = float(samples[:, 1].max())
        fields = ["rows", "c", "parts", "grad", "secant", "stats", "recorded", "work"]
        main = records(folder, [f"dual_{i:03d}" for i in range(6)], fields)
        for key, arm in result["arms"].items():
            probe = records(folder, [f"{tag}_{key}_{i:03d}" for i in range(6)], fields)
            if np.any(probe["stats"][..., 0]) or not np.all(probe["stats"][..., 3] == 500):
                raise ArithmeticError("Incomplete hierarchy evaluation")
            comparison = signals(main, probe, scales, d["names"])
            if source == "jacobians":
                arm["vs_direct"] = comparison
            np.testing.assert_array_equal(probe["work"].sum((0, 1)), arm["phase_counts"])
            if source == "ordering":
                arm["vs_native"] = comparison
            if key in ("window", "combined", "together"):
                from .work_counts import anchored_totals

                arm["work_by_copy"] = anchored_totals(probe["work"])
            delta = probe["parts"][:, :3] - main["parts"][:, :3]
            np.testing.assert_allclose(
                np.max(abs(delta.sum(-1))),
                arm["max_loglike_change"],
                rtol=1e-9,
                atol=1e-10,
            )
            arm["unchanged"] = {name: np.array_equal(main[name], probe[name]) for name in fields}
        if source == "ordering":
            if not all(result["arms"]["native"]["unchanged"].values()):
                raise ArithmeticError("Repeating the unrolled reference changed the result")
            pairs = [("directed", "combined"), ("window", "combined")]
            if "together" in result["arms"]:
                pairs.append(("combined", "together"))
            for label, other in pairs:
                left, right = [
                    records(folder, [f"ordering_{key}_{i:03d}" for i in range(6)], fields)
                    for key in (label, other)
                ]
                result["arms"][other]["vs_" + label] = signals(left, right, scales, d["names"])
        if source == "jacobians" and "window" in result["arms"]:
            a, b = [
                records(folder, [f"jacobians_{key}_{i:03d}" for i in range(6)], fields)
                for key in ("fields", "window")
            ]
            result["arms"]["window"]["vs_fields"] = signals(a, b, scales, d["names"])
            result["arms"]["window"]["same_as_fields"] = {
                field: np.array_equal(a[field], b[field]) for field in fields if field != "work"
            }
        if source == "jacobians" and "full_saves" in result["arms"]:
            a, b = [
                records(folder, [f"jacobians_{key}_{i:03d}" for i in range(6)], fields)
                for key in ("coupled", "full_saves")
            ]
            result["arms"]["full_saves"]["same_as_selected"] = {
                field: np.array_equal(a[field], b[field]) for field in fields
            }
        if source == "dynamics":
            early = records(folder, [f"dynamics_early_{i:03d}" for i in range(6)], fields)
            for key, arm in result["arms"].items():
                probe = records(folder, [f"dynamics_{key}_{i:03d}" for i in range(6)], fields)
                arm["same_as_early"] = {
                    field: np.array_equal(early[field], probe[field]) for field in fields
                }
                arm["vs_early"] = signals(early, probe, scales, d["names"])
                if key == "quiet":
                    saved = records(
                        folder, [f"dynamics_quiet_{i:03d}" for i in range(6)], ["skipped"]
                    )["skipped"]
                    np.testing.assert_array_equal(saved.sum((0, 1)), arm["skipped_per_phase"])
                    if not all(arm["same_as_early"].values()):
                        raise ArithmeticError("Eliding exact zeros changed the output")
    if "source_tiles" in d:
        from .source_profile import summarize as source_summary

        result = ans["source_tiles"] = source_summary(folder, d, signals, records, scales)
        p = d["source_tiles"]
        samples = trace[(trace[:, 0] >= p["start"]) & (trace[:, 0] <= p["end"])]
        result["peak_board_MiB"] = float(samples[:, 1].max())
    if "tail_work" in d:
        from .tail_work import summarize as tail_summary

        result = ans["tail_work"] = tail_summary(folder, d)
        p = d["tail_work"]
        samples = trace[(trace[:, 0] >= p["start"]) & (trace[:, 0] <= p["end"])]
        result["peak_board_MiB"] = float(samples[:, 1].max())
    if "optical_work" in d:
        from .optical_work import summarize

        probe = d["optical_work"]
        result = ans["optical_work"] = summarize(folder, probe, scales)
        sampled = trace[(trace[:, 0] >= probe["start"]) & (trace[:, 0] <= probe["end"])]
        result["peak_board_MiB"] = float(sampled[:, 1].max())
    return ans


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--modes", nargs="+", default=["double", "single"])
    p.add_argument(
        "--main-only",
        action="store_true",
        help="Read only complete serial and overlap passes, ignoring optional probes",
    )
    p.add_argument(
        "--completed-probes",
        action="store_true",
        help="List unfinished optional probes without analyzing them. Require the full main run.",
    )
    a = p.parse_args()
    if a.main_only and a.completed_probes:
        p.error("Choose one probe selection mode")
    data = {
        m: report(a.run, a.baseline, m, main_only=a.main_only, completed_probes=a.completed_probes)
        for m in a.modes
    }
    a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
