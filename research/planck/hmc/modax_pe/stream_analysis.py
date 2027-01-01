"""Replay the direct kernel and compare its retained draws to independent chains."""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np
from reference.contours import CAPTION, plot
from reference.cost import telemetry
from reference.diagnose import comparison, summarize, write
from reference.limits import run as compare_limits
from reference.samples import NAMES, read_json

from .compare_interior import round_trip
from .endpoint_plan import FIVE_FIELD, TABLE_SKIES
from .replay_direct import audit


def validate_split(s):
    """Reject incomplete or mislabeled endpoint trials before publishing any draws."""
    mode = s.get("phase_precision")
    options = s["target_options"]
    if options.get("evolution_profile") != (s.get("common_grid") or {}).get("evolution_profile"):
        raise ValueError("Mismatched perturbation and projection modes")
    wide = s.get("value_group_size") == 32
    if wide or "warp_layout" in s:
        from .endpoint_plan import EndpointPlan

        plan = EndpointPlan.from_groups(s["chains"], s["chain_groups"])
        name = (options.get("evolution_profile") or {}).get("name")
        plan.validate(
            rolling=s["pipeline_rounds"],
            prefetch=s["prefetch"],
            common=s.get("common_grid"),
            evolution=name,
        )
        five = mode == "sss" and name in FIVE_FIELD
        if five:
            grid = s["common_grid"]
            if grid.get("group_width") != 32 or grid.get("optical_width") != 16:
                raise ValueError("Expected one warp per mode and two 16-row optical groups")
            layout = plan.launch(164, s["observer_images"], five=True)
        else:
            layout = plan.launch(200, s["double_build"]["images"])
        if not (
            s.get("pilot_bank")
            and s["pilot_kicks"]
            and (mode is None or five)
            and s["value_groups"] == plan.batches
            and s["value_group_size"] == 32
            and s.get("warp_layout") == layout
        ):
            raise ValueError("Unexpected full-warp endpoint layout")
    if mode is not None:
        from .double_launch import TARGET
        from .phase_precision import policy

        expected = dict(source_sha256=TARGET, max_step=0.03, saves="selection")
        if (options.get("evolution_profile") or {}).get("name") in FIVE_FIELD:
            from .growth_guard import kernel

            if mode != "sss":
                raise ValueError("Use the five-field observer only with single-precision stages")
            expected = kernel()
        if not (
            mode in ("dss", "sss")
            and s["endpoint"] == "modax Rodas5P " + mode.upper()
            and s["diagnostic_precision"]
            and s["ode_precision"] == mode
            and s["kernel"] == expected
            and s.get("pilot_bank")
            and s["pilot_kicks"]
            and s.get("external_ode")
            and (s["value_group_size"] == 16 or wide)
            and s["endpoint_sky"] in TABLE_SKIES
            and (s.get("common_grid") or {}).get("storage") == "float32"
            and options["lu"] == "per-regime"
            and options.get("precision_by_system") == s.get("precision_by_system") == policy(mode)
            and ("double_build" in s) == ("d" in mode)
        ):
            raise ValueError("Incomplete precision trial")
        if "d" in mode and (
            s["double_build"]["precision"] != "double" or s["double_build"]["kernel"] != expected
        ):
            raise ValueError("Unexpected double image for the precision trial")
        return
    expected = "CUDA Rodas5P FP64"
    if "double_build" in s:
        if s["double_build"]["precision"] != "double" or options["lu"] != "fp64":
            raise ValueError("Incomplete FP64 modax endpoint")
        expected = "modax Rodas5P FP64"
    if s["endpoint"] != expected or s["diagnostic_precision"] or s["ode_precision"] != "double":
        raise ValueError("Unexpected split endpoint")


def thermal_contract(report):
    """Reject a partial or unrecognized CPU target change before drawing a contour."""
    thermal = report.get("endpoint_thermal")
    grid = report.get("common_grid") or {}
    if grid.get("endpoint_thermal") != thermal:
        raise ValueError("Conflicting thermal histories for radial grid and physical target")
    if thermal is not None:
        from .thermal_values import endpoint_settings

        allowed = [
            endpoint_settings(opacity=p, thermal_lu=u)
            for p, u in ((True, False), (False, True), (True, True))
        ]
        if isinstance(thermal, dict) and thermal.get("output") in (
            "parallel-hermite",
            "parallel-rodas5p",
        ):
            rodas = thermal["output"] == "parallel-rodas5p"
            if rodas and thermal.get("integrator") == "hydrogen-rodas5p":
                rodas = "hydrogen"
            elif rodas and thermal.get("integrator") == "binary-hydrogen-rodas5p":
                rodas = "binary"
            if rodas and (grid.get("evolution_profile") or {}).get("name") != "combined164":
                raise ValueError("Rodas5P chemistry requires the matching combined164 target")
            n = report.get("value_group_size", 0)
            workers = report.get("host_workers", 0)
            if (
                type(n) is not int
                or type(workers) is not int
                or workers < 1
                or n <= 0
                or n % (2 * workers)
            ):
                raise ValueError("Missing or inconsistent CPU worker layout")
            allowed.append(
                endpoint_settings(
                    opacity=True, thermal_lu=True, batch_width=n // workers, thermal_rodas=rodas
                )
            )
        if thermal not in allowed or not report.get("external_ode") or not report.get("pilot_bank"):
            raise ValueError("Unsupported thermal history at the physical endpoint")
    return thermal


def sky_source(split, grid, phase=None, spline=None):
    """Use a distinct, renderable source name for each numerical target."""
    source = "ABCMB-split" if split else "ABCMB-modax-direct"
    if grid:
        if not split or grid.get("storage") not in ("float64", "float32"):
            raise ValueError("Unsupported physical target for the rescaled radial grid")
        source += "-common-grid"
        if grid["storage"] == "float32":
            source += "-table32"
    if phase is not None:
        if not (grid and grid["storage"] == "float32" and phase in ("dss", "sss")):
            raise ValueError("Unexpected precision trial")
        source += "-" + phase
    if spline:
        if spline not in ("quintic", "weighted"):
            raise ValueError("Unsupported primary spline target")
        source += "-" + spline
    if grid and grid.get("endpoint_thermal"):
        thermal = grid["endpoint_thermal"]
        if thermal["opacity"] == "gauss":
            source += "-opacity"
        if thermal.get("chord", thermal.get("linear")) == "inline-pivoted-lu":
            source += "-lu"
        if thermal.get("output") in ("parallel-hermite", "parallel-rodas5p"):
            source += "-batched"
    if grid:
        from .common_value import check_products, check_profile

        if check_products(grid) is not None:
            source += "-source32"
        profile = check_profile(grid)
        if grid.get("time_projection") is not None:
            source += "-time224" if profile is None else "-" + profile
        if grid.get("evolution_profile"):
            from .mode_budget import check_physical

            if profile != "disco" or phase != "sss":
                raise ValueError("Weighted evolution requires the banded SSS endpoint")
            source += "-" + check_physical(grid["evolution_profile"])
    if grid and grid.get("lens_residual") is not None:
        from .common_value import check_residual

        fraction = check_residual(grid)
        source += "-lens-full" if fraction == 1.0 else "-lens-eighth"
    if grid:
        method = (grid.get("endpoint_thermal") or {}).get("integrator")
        if method == "rodas5p":
            source += "-rodas"
        elif method == "hydrogen-rodas5p":
            source += "-hydrogen"
        elif method == "binary-hydrogen-rodas5p":
            source += "-binary"
    if source not in CAPTION:
        raise ValueError(f"No corner-plot caption for {source}")
    return source


def live_options_match(record, expected):
    """Older runs predate the opt-in horizon approximation and always used the full hierarchy."""
    from dataclasses import asdict
    import json

    return {"horizon": None, **record} == json.loads(json.dumps(asdict(expected)))


def live_source(s):
    """Identify the integrator and numerical target used with fresh physical columns."""
    from reference.paired_stream import live_label
    from . import band_force, growth_guard
    from .mode_budget import check_physical

    profile = s["live_band"]
    label = live_label(profile)
    passive = profile.get("passive_tau", False)
    shared = check_physical(profile["physical"]) == "guarded164"
    if not (
        s.get("endpoint_sky") == "banded-live"
        and s.get("diagnostic_precision")
        and s.get("ode_precision") == "single"
        and s.get("chains") in (8, 16, 32)
        and s.get("group_size", 8) == 8
        and s.get("chain_groups", 1) * 8 == s["chains"]
        and (s["chains"] > 8) == bool(s.get("prefetch_check"))
        and s.get("column_pullback")
        and not s.get("pilot_bank")
        and not s.get("common_grid")
        and s.get("integrator") != "split"
        and s["kernel"].get("shared_steps") == (growth_guard.settings() if shared else None)
        and profile["derivative"] == "live physical columns"
        and live_options_match(s["options"], band_force.options(s["kernel"], passive_tau=passive))
    ):
        raise ValueError("Incomplete live 164-mode response contract")
    if s.get("integrator") == "live_rotation":
        if not (
            s.get("retained_columns")
            and s.get("separate_foreground")
            and not s.get("pilot_kicks")
            and not s.get("drift_queue")
            and s["steps"] == 1
            and 0 < s["dt"] < np.pi
        ):
            raise ValueError("One live rotation requires retained physical columns")
        label += "-rotation"
    elif s.get("integrator", "verlet") != "verlet":
        raise ValueError("Unknown live integrator")
    return label


def load_runs(path, report):
    records = []
    keys = ("x", "accepted", "retained", "delta", "prob")
    if report.get("foreground"):
        keys += ("fg_accept", "fg_count", "fg_delta")
    if report.get("common_grid"):
        keys += ("radial_scale",)
    for i in range(report["blocks"]):
        with np.load(path / f"block_{i:04d}.npz", allow_pickle=False) as b:
            records.append(dict(endpoint=b["trial"][:, -1], **{k: b[k] for k in keys}))
    return {k: np.concatenate([d[k] for d in records]) for k in records[0]}


def export(path, x, raw, burn):
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "chain",
                "round",
                "accepted",
                "probability",
                *(
                    ["foreground_accepted", "foreground_valid_candidates", "foreground_log_ratio"]
                    if "fg_accept" in raw
                    else []
                ),
                "Plik",
                "Commander",
                "SimAll",
                "log_prior",
                *NAMES,
            ]
        )
        for i, rows in enumerate(x, burn):
            for j, row in enumerate(rows):
                out.writerow(
                    [
                        j + 1,
                        i + 1,
                        int(raw["accepted"][i, j]),
                        raw["prob"][i, j],
                        *(
                            [
                                int(raw["fg_accept"][i, j]),
                                int(raw["fg_count"][i, j]),
                                raw["fg_delta"][i, j],
                            ]
                            if "fg_accept" in raw
                            else []
                        ),
                        *raw["retained"][i, j],
                        *row,
                    ]
                )


def analyze(base, out, controls):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use a separate x64 CPU process")
    out.mkdir(exist_ok=True, parents=True)
    folder = base / "stream"
    s = read_json(folder / "summary.json")
    if (
        s["names"] != NAMES
        or s["components"] != ["Plik", "Commander", "SimAll", "prior"]
        or s["lens_reconstruction"]
        or s["endpoint_lowE"] != "SimAll table"
        or s["name"] != "modax"
        or not s["independent_rows"]
        or not s["amplitude"]
    ):
        raise ValueError("Unexpected target or physical backend")
    earlier = sorted(folder.glob("earlier_*.csv"))
    log = np.concatenate([telemetry(p) for p in [*earlier, base / "gpu_samples.csv"]])
    if not np.all(np.diff(log[:, 0]) > 0):
        raise ValueError("Overlapping telemetry segments")
    first_start = s.get("first_start", s["start"])
    checked = audit(folder, log)
    backward = round_trip(folder, s)
    if backward["paths"] != s["block"] * s["chains"]:
        raise ValueError("Incomplete reverse trajectories")
    write(checked, out / "decisions.json")
    write(backward, out / "reverse.json")
    fixed_response = bool(s.get("pilot_kicks"))
    if s.get("integrator") == "split" and not fixed_response:
        from .reverse_detail import diagnose

        write(diagnose(folder), out / "reverse-detail.json")
    raw = load_runs(folder, s)
    if raw["x"].shape != (s["completed"], s["chains"], 27):
        raise ValueError("Missing positions")
    duration = s["end"] - first_start
    split = s.get("integrator") == "split"
    if split:
        validate_split(s)
    from .primary_spline import check as validate_spline

    thermal = thermal_contract(s)
    spline = validate_spline(folder, s)
    if s.get("live_band") or s.get("endpoint_sky") == "banded-live":
        source = live_source(s)
    else:
        source = sky_source(split, s.get("common_grid"), s.get("phase_precision"), spline)
    coverage = None
    if s.get("common_grid"):
        from .common_value import audit as grid_audit

        coverage = grid_audit(raw["radial_scale"], s["common_grid"], s["completed"], s["chains"])
    info = dict(
        source=source,
        primary_spline=s.get("primary_spline"),
        endpoint_thermal=thermal,
        source_products=(s.get("common_grid") or {}).get("source_products"),
        time_projection=(s.get("common_grid") or {}).get("time_projection"),
        lens_residual=(s.get("common_grid") or {}).get("lens_residual"),
        projection_profile=(s.get("common_grid") or {}).get("projection_profile"),
        evolution_profile=(s.get("common_grid") or {}).get("evolution_profile")
        or (s.get("live_band") or {}).get("physical"),
        **({"live_band": s["live_band"]} if s.get("live_band") else {}),
        ode_precision=s["ode_precision"],
        diagnostic_precision=s["diagnostic_precision"],
        column_pullback=s.get("column_pullback", False),
        retained_columns=s.get("retained_columns", False),
        chains=s["chains"],
        rounds=s["completed"],
        seed=s["seed"],
        session_wall_s=duration,
        acceptance=float(raw["accepted"].mean()),
        by_chain=raw["accepted"].mean(0).tolist(),
        max_abs_log_ratio=float(abs(raw["delta"]).max()),
        over_1000=int(np.sum(abs(raw["delta"]) > 1000)),
        original_lowE=True,
        conditional_foreground=checked.get("foreground"),
        multiple_try=s.get("multiple_try", False),
    )
    from .move_stats import analyze as motion

    stats, x = summarize(raw["x"], info)
    if s.get("warm_frame"):
        stats["run"]["warm_frame"] = s["warm_frame"]
    write(motion(folder, raw, stats), out / "moves.json")
    if split and not fixed_response:
        from .split_work import profile

        write(
            profile(folder, s, stats["discarded_per_chain"], stats["kept_per_chain"]),
            out / "split-work.json",
        )
    stem = out / "direct"
    write(stats, stem.with_suffix(".json"))
    np.savez(stem.with_suffix(".npz"), x=x, names=np.asarray(NAMES))
    if fixed_response:
        from .momentum_control import report as controlled_means

        write(controlled_means(out, source=folder), out / "mean-control.json")
    export(
        out / ("ABCMB-split-HMC-27.csv" if split else "ABCMB-direct-HMC-27.csv"),
        x,
        raw,
        stats["discarded_per_chain"],
    )
    with_reverse = s["reverse"]["end"] - first_start
    if with_reverse <= duration or s["reverse"]["start"] < s["end"]:
        raise ValueError("The reverse launch must follow the sampling clock")
    span = log[(log[:, 0] >= first_start) & (log[:, 0] <= s["end"])]
    if span.size == 0:
        raise ValueError("Missing board samples")
    perf = dict(
        per_round_s=checked["per_round_s"],
        chains=s["chains"],
        physical_gradients_per_proposal=0 if s.get("tau_kick") or fixed_response else s["steps"],
        pilot_kicks=fixed_response,
        pilot_response_sha256=s.get("pilot_response_sha256"),
        linear_response=s.get("linear_response"),
        pilot_points=s.get("response_points"),
        partial_gradients_per_proposal=s["steps"] if s.get("tau_kick") else 0,
        kick_ode_directions=s.get("kick_ode_directions", 4),
        pilot_ode_directions=s.get("pilot_ode_directions", 4),
        score_kicks_per_proposal=(
            2 if fixed_response or s.get("integrator") == "live_rotation"
            else s["steps"] * s.get("inner_steps", 1)
        ),
        inner_steps=s.get("inner_steps", 1),
        hmc_coordinates=9 if s.get("separate_foreground", False) else len(s["names"]),
        conditional_foreground=checked.get("foreground"),
        multiple_try=s.get("multiple_try", False),
        foreground_candidates=s.get("foreground", 0),
        retained_columns=s.get("retained_columns", False),
        value_only_endpoints_per_proposal=int(split),
        monitor_gap_s=float(np.max(np.diff(span[:, 0]))),
        session_wall_s=duration,
        session_with_reverse_s=with_reverse,
        min_joint_bulk_per_second_with_reverse=stats["joint"]["min_ess_bulk"] / with_reverse,
        session_peak_MiB=float(np.max(span[:, 1])),
        endpoint_sky=s.get("endpoint_sky", "native"),
        common_grid=s.get("common_grid"),
        primary_spline=s.get("primary_spline"),
        endpoint_thermal=thermal,
        source_products=(s.get("common_grid") or {}).get("source_products"),
        time_projection=(s.get("common_grid") or {}).get("time_projection"),
        lens_residual=(s.get("common_grid") or {}).get("lens_residual"),
        projection_profile=(s.get("common_grid") or {}).get("projection_profile"),
        evolution_profile=(s.get("common_grid") or {}).get("evolution_profile")
        or (s.get("live_band") or {}).get("physical"),
        **({"live_band": s["live_band"]} if s.get("live_band") else {}),
        radial_coverage=coverage,
        warm_frame=s.get("warm_frame"),
        endpoint_projection=s["projection"],
        host_workers=s.get("host_workers", 1),
        atomic_rates=s.get("atomic_rates", False),
        angular_response=s.get("angular_response", False),
        merged_saves=s.get("options", {}).get("merge_saves", False),
        scan_s=s["series"][-1]["end"] - s["series"][0]["start"],
        through_first_block_s=s["series"][0]["end"] - first_start,
        allocations=1 + len(earlier) + s.get("missing_boards", 0),
        missing_boards=s.get("missing_boards", 0),
        resumed_blocks=s.get("resumed_blocks", 0),
        active_blocks_s=sum(row["first_s"] for row in s["series"]),
        setup_s=s["model_s"],
        host_setup_s=s["host_setup_s"],
        initial_joint_s=None if s.get("pilot_bank") is not None else s["initial_joint"]["first_s"],
        pilot_bank=s.get("pilot_bank"),
        external_ode=s.get("external_ode", False),
        metric_s=s["metric_s"],
        force_build=s["force_build"],
        force=s["force"]["median_s"],
        scan_build=s["scan_build"],
        forward_orbit_solutions=s["completed"]
        * (s["steps"] + int(split and not fixed_response))
        * s["chains"],
        orbits_per_second=s["chains"] / checked["per_round_s"],
        min_cosmology_bulk_per_second=stats["cosmology"]["min_ess_bulk"] / duration,
        min_joint_bulk_per_second=stats["joint"]["min_ess_bulk"] / duration,
    )
    if s.get("live_band") and s["live_band"].get("passive_tau"):
        perf.update(passive_tau=True, passive_comparison=s.get("passive_comparison"))
    if s.get("live_band") and s["chains"] > 8:
        from .chain_groups import live_work

        if s.get("drift_queue"):
            perf["drift_queue"] = True
            if "drift_comparison" in s:
                diagnostic = s["drift_comparison"]
                if len(diagnostic["pairs"]) != 2 or any(
                    p["differences"]["decisions"] != s["chains"] * s["block"]
                    for p in diagnostic["pairs"]
                ):
                    raise ValueError("Incomplete paired drift audit")
                perf.update(
                    drift_comparison=diagnostic,
                    session_with_controls_s=diagnostic["end"] - first_start,
                )
        perf.update(
            chain_groups=s["chain_groups"],
            group_size=s["group_size"],
            prefetch=s["prefetch"],
            prefetch_check=s["prefetch_check"],
            production_host=live_work(s),
        )
    if split:
        from .chain_groups import production_work

        perf.update(
            phase_precision=s.get("phase_precision"),
            precision_by_system=s.get("precision_by_system"),
            projection=s["optics"],
            kick_scale=s.get("kick_scale"),
            merged_saves=s.get("force_options", {}).get("merge_saves", False),
            save_comparison=s.get("save_comparison"),
            passive_tau=s.get("force_options", {}).get("passive_tau", False),
            ceiling_scope=s.get("kernel", {}).get("ceiling_scope"),
            sweep_limber=s.get("sweep_limber", False),
            passive_comparison=s.get("passive_comparison"),
            proposal_precision=s["proposal_precision"],
            endpoint=s["endpoint"],
            group_pullback=s.get("group_pullback", False),
            double_build=s.get("double_build"),
            force_cell_order=s.get("force_cell_order", 0),
            saha_panels=s.get("saha_panels", False),
            adjoint_sky=s.get("adjoint_sky", False),
            chain_groups=s.get("chain_groups", 1),
            group_size=s.get("group_size", s["chains"]),
            value_groups=s.get("value_groups", s.get("chain_groups", 1)),
            value_group_size=s.get("value_group_size", s.get("group_size", s["chains"])),
            prefetch=s.get("prefetch", False),
            pipeline_rounds=s.get("pipeline_rounds", False),
            pipeline_blocks=s.get("pipeline_blocks"),
            round_comparison=s.get("round_comparison"),
            interleave=s.get("interleave", False),
            prefetch_check=s.get("prefetch_check"),
            host_counters=s.get("host_counters"),
            production_host=production_work(s),
            initial_force_vs_columns=s.get("initial_force_vs_columns"),
            target_build=s["target_build"],
            target=s["target_cost"]["median_s"],
        )
    write(perf, out / "performance.json")
    draft = (
        backward["lowE_mismatches"] > 0
        or stats["joint"]["max_rhat"] > 1.01
        or min(stats["joint"]["min_ess_bulk"], stats["joint"]["min_ess_tail"]) < 400
    )
    CAPTION["ABCMB-modax-direct"] = "modax   /   direct HMC"
    CAPTION["ABCMB-split"] = "ABCMB   /   split HMC"
    if s["diagnostic_precision"]:
        draft = True
        if not split:
            CAPTION["ABCMB-modax-direct"] = "modax   /   " + s["ode_precision"] + " test"
    plot(stem, None, out / ("ABCMB-split-HMC" if split else "ABCMB-direct-HMC"), draft)
    for p in controls:
        other = read_json(p.with_suffix(".json"))
        if other["run"].get("seed") == s["seed"]:
            raise ValueError("Independent random streams required")
        write(comparison(stats, other), out / (p.name + "-contrast.json"))
        compare_limits(stem, p, out / (p.name + "-limits.json"))
        plot(
            stem,
            p,
            out / (("ABCMB-split-vs-" if split else "ABCMB-direct-vs-") + p.name),
            draft or other["joint"]["max_rhat"] > 1.01,
        )
    print(info)
    print(stats["cosmology"], stats["joint"])
    print(perf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("controls", type=Path, nargs="*")
    analyze(**vars(p.parse_args()))
