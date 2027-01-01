"""Audit an independent 32-chain replay, restoring chain axes before estimating shifts."""

import argparse
import json
from pathlib import Path

import numpy as np

from abcmb.utils import bessel
from forward.class_anchor import TIGHT
from projection.multipoles import matrix
from reference.compare_resolution import class_run, meta, rows
from reference.cost import telemetry
from reference.paired_endpoints import contrast
from reference.samples import NAMES, read_json
from .common_endpoints import FIDUCIAL
from .common_report import spectra
from .endpoint_batch import validate_rows
from .endpoint_resolution import load_run
from .measure import digest
from .paired import add_bands
from .phase_precision import policy
from .primary_replay import LAYOUTS, WARMUP, schedule


def check_log(folder, log, x, ids, source):
    grid = log["common"]
    nodes = np.asarray(bessel.table_ells(bessel.table_indices(2, 3762)))
    ell = np.arange(2, 3763)
    systems = LAYOUTS
    matrices = (("cubic", 3), ("quintic", 5))
    controlled = "controller_methods" in grid
    if controlled:
        from projection import compact_projector, ray_bands
        from . import source_control
        from .thermal_values import endpoint_settings

        methods = list(source_control.NAMES)
        expected_scope = "probe"
        if "growth_replay" in grid:
            from .growth_replay import check as verify_growth

            methods = verify_growth(log)
            expected_scope = "growth"
        elif "mode_budget" in grid:
            expected_scope = None
            from .mode_budget import check

            methods = list(check(grid))
            if log["wave_sha256"] != grid["mode_budget"]["modes"]["200"]["waves"]:
                raise ValueError("Wrong full wave set")
        rule = grid["time_projection"]
        expected = ray_bands.metadata(
            grid["tiles"],
            rule["ranges"],
            rule["clock"],
            cmb=148 if "growth_replay" in grid else 184,
        )
        if (
            grid["controller_methods"] != methods
            or grid["controller"] != source_control.record()
            or grid["compact_lensing"] != compact_projector.metadata()
            or any(grid[k] != v for k, v in expected.items())
            or log["refinement"].get("ceiling_scope") != expected_scope
            or grid["long_count"] != 0
            or "double_build" in log
            or log.get("endpoint_thermal")
            != endpoint_settings(opacity=True, thermal_lu=True, batch_width=8)
        ):
            raise ValueError("Changed error controllers or optical settings")
        systems = {k: (k,) for k in methods}
        matrices = matrices[1:]
    elif "ray_methods" in grid:
        from projection import time_panels, compact_projector, ray_bands
        from .compact_replay import RAY_METHODS
        from .thermal_values import endpoint_settings

        band = grid["band_layout"]
        policy_record = band["time_projection"]
        crop = ray_bands.metadata(grid["tiles"], policy_record["ranges"], policy_record["clock"])
        if (
            grid["ray_methods"] != list(RAY_METHODS)
            or grid["compact_lensing"] != compact_projector.metadata()
            or any(grid[k] != v for k, v in time_panels.metadata(grid["tiles"]).items())
            or any(band[k] != v for k, v in crop.items())
            or grid["schedule"] != band["schedule"]
            or grid["tiles"] != band["tiles"]
            or "double_build" in log
            or log.get("endpoint_thermal")
            != endpoint_settings(opacity=True, thermal_lu=True, batch_width=8)
        ):
            raise ValueError("Changed line-of-sight or physical endpoint settings")
        systems = {"sss": RAY_METHODS}
        matrices = matrices[1:]
    elif "compact_methods" in grid:
        from projection import time_panels, compact_projector
        from .compact_replay import METHODS
        from .thermal_values import endpoint_settings

        if (
            grid["compact_methods"] != list(METHODS)
            or grid["compact_lensing"] != compact_projector.metadata()
            or not grid["control_wigner_bytes"] > grid["compact_lensing"]["table_bytes"]
            or any(grid[k] != v for k, v in time_panels.metadata(grid["tiles"]).items())
            or grid["method"] != "offset-batch"
            or grid["schedule"]["radials"] != 3
            or grid["lens_width"] != 2
            or "double_build" in log
            or log.get("endpoint_thermal")
            != endpoint_settings(opacity=True, thermal_lu=True, batch_width=8)
        ):
            raise ValueError("Changed compact optics or endpoint settings")
        systems = {"sss": METHODS}
        matrices = matrices[1:]
    elif "residual_methods" in grid:
        from projection import time_panels
        from .residual_replay import FRACTION, METHODS
        from .thermal_values import endpoint_settings

        expected = endpoint_settings(opacity=True, thermal_lu=True, batch_width=8)
        if (
            grid["residual_methods"] != list(METHODS)
            or grid["residual_fraction"] != FRACTION
            or grid["projected"] != time_panels.metadata(grid["tiles"])
            or grid["method"] != "offset-batch"
            or grid["schedule"]["radials"] != 3
            or grid["lens_width"] != 2
            or "double_build" in log
            or "channel_products" in grid
            or log.get("endpoint_thermal") != expected
            or not grid["angular_bytes"][0] > grid["angular_bytes"][1] > 0
            or len(set(grid["angular_weights_sha256"])) != 2
        ):
            raise ValueError("Changed residual replay configuration")
        systems = {"sss": METHODS}
        matrices = matrices[1:]
    elif "channel_products" in grid:
        from projection.source_product import PRODUCTS

        if (
            grid["channel_products"] != list(PRODUCTS)
            or grid["method"] != "offset-batch"
            or grid["schedule"]["radials"] != 3
            or grid["lens_width"] != 2
            or log.get("double_build") is not None
        ):
            raise ValueError("Changed three-channel replay configuration")
        systems = {"sss": tuple(PRODUCTS)}
        matrices = matrices[1:]
    elif grid["methods"] != ["combined", "offset", "offset-batch"]:
        raise ValueError("Changed angular layouts")
    for key, degree in matrices:
        expected = matrix(nodes, ell, degree=degree, dl=False)
        if grid[key + "_sha256"] != digest(expected):
            raise ValueError("Changed primary interpolation")
    if (
        log["stream_sha256"] != source
        or log["input_sha256"] != digest(x)
        or log["names"] != NAMES
        or log["batch"] != 16
        or log["completed"] != len(x)
        or len(log["calls"]) != len(x)
        or log["lens_reconstruction"]
        or not log["atomic_rates"]
        or log["options"]["nominal"]["tighten"] != 1.0
        or log["refinement"]["max_step"] != 0.03
        or log["precision_by_system"] != {k: policy("sss" if controlled else k) for k in systems}
        or grid["storage"] != "float32"
        or (
            not controlled
            and "ray_methods" not in grid
            and "compact_methods" not in grid
            and 2 * grid["table_bytes"] != grid["master_table_bytes"]
        )
    ):
        raise ValueError("Incomplete precision or endpoint contract")
    np.testing.assert_array_equal(ids, log["rounds"])
    with np.load(folder / "reference.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["rows"], FIDUCIAL)
        if digest((f["chi"], f["measure"])) != log["reference_sha256"]:
            raise ValueError("Changed physical grid")
    for i in range(len(x)):
        item = log["calls"][str(i)]
        if item["order"] != [[k, v] for k, v in schedule(i, systems)]:
            raise ValueError("Incorrect method order")
        q = np.asarray(item["scale"])
        if (
            q.shape != (16,)
            or not np.isfinite(q).all()
            or np.max(abs(q - 1)) > grid["schedule"]["margin"]
        ):
            raise ValueError("Input outside the shared radial grid")
        for methods in systems.values():
            for key in ("ode_s", "phase_trials", "phase_rejected", "status_sha256"):
                if any(item[k][key] != item[methods[0]][key] for k in methods):
                    raise ValueError("Perturbation evolution changed across projection choices")
    return systems


def angular_cost(log):
    """Use matched, same-history projection timings. Across-process DISCO times are separate."""
    grid = log.get("common", {})
    products = (
        grid.get("channel_products")
        or grid.get("residual_methods")
        or grid.get("compact_methods")
        or grid.get("ray_methods")
        or grid.get("controller_methods")
    )
    tags = products or ("corrected", "offset", "batch")
    x = np.asarray(
        [
            [log["calls"][str(i)][tag]["project_score_s"] for tag in tags]
            for i in range(WARMUP, log["completed"])
        ]
    )
    if x.shape != (60, len(tags)) or not np.all(np.isfinite(x) & (x > 0)):
        raise ValueError("Expected 60 positive matched projection times")

    def paired(a, b):
        ratio = a / b
        return dict(
            median=float(np.median(ratio)),
            p10=float(np.quantile(ratio, 0.1)),
            p90=float(np.quantile(ratio, 0.9)),
            improved=int((a > b).sum()),
            count=len(ratio),
            mean_saved_s=float(np.mean(a - b)),
        )

    if products:
        return {
            a + "_over_" + b: paired(x[:, i], x[:, j])
            for i, a in enumerate(tags)
            for j, b in enumerate(tags)
            if i < j
        }
    ref, pair, group = x.T
    return dict(
        corrected_over_offset=paired(ref, pair),
        offset_over_batch=paired(pair, group),
        corrected_over_batch=paired(ref, group),
    )


def report(out, control, tight, bands_data=None):
    folder = out / "regimes"
    log = read_json(folder / "summary.json")
    base = meta(control)
    ids = np.arange(97, 378, 8)
    x, ref, retained, d, parent = rows(control, ids, ("x", "cobaya", "sky", "abcmb"))
    flat, recorded = validate_rows(x, d, ids, population=True)
    systems = check_log(folder, log, flat, ids, base["stream_sha256"])
    products = "channel_products" in log["common"]
    residual = (
        "residual_methods" in log["common"]
        or "compact_methods" in log["common"]
        or "ray_methods" in log["common"]
        or "controller_methods" in log["common"]
    )
    sky, terms, costs = {"retained": retained}, {"retained": np.zeros_like(d[..., :3])}, {}
    for regime, methods in systems.items():
        for name in methods:
            modes = 164 if "growth_replay" in log["common"] else 200
            if "mode_budget" in log["common"]:
                from .mode_budget import methods as wave_methods

                modes = wave_methods(log["common"]["mode_budget"]["controller"])[name][1]
            c, parts, cost = load_run(folder, log, name, flat, recorded, skip=WARMUP, modes=modes)
            for i in range(len(flat)):
                with np.load(folder / f"{name}_{i:03d}.npz", allow_pickle=False) as f:
                    if digest(f["stats"]) != log["calls"][str(i)][name]["status_sha256"]:
                        raise ValueError("Changed solver status")
            sky[name] = c.reshape(*x.shape[:2], 4, 2509)
            terms[name] = parts.reshape(*x.shape[:2], 3) - d[..., :3]
            costs[name] = dict(
                cost, policy=regime, total_s=cost["ode_s"] + cost["projection_with_score_s"]
            )
    trace = telemetry(out / "gpu_samples.csv")
    conditional = None
    if "z_reion" in log["calls"]["0"]:
        from . import disco_values

        c, parts, costs["disco"], conditional = disco_values.load(
            out, log, flat, recorded, trace, skip=WARMUP
        )
        sky["disco"] = c.reshape(*x.shape[:2], 4, 2509)
        terms["disco"] = parts.reshape(*x.shape[:2], 3) - d[..., :3]
    sky["tight"], values, worker = class_run(
        tight, "tight", TIGHT, base, ids, parent, x, ref[..., 3]
    )
    terms["tight"] = values - d[..., :3]
    stats, errors = {}, {}
    pairs = [
        ("retained", "moving"),
        ("moving", "quintic"),
        ("single", "corrected"),
        ("quintic", "early64"),
        ("early64", "corrected"),
        ("corrected", "offset"),
        ("offset", "batch"),
    ]
    if products:
        pairs = [("batch", name) for name in costs if name != "batch"]
        pairs.append(("separate32", "joined32"))
    if residual:
        from itertools import combinations

        pairs = list(combinations(costs, 2))
    for a, b in pairs + [(name, "tight") for name in costs]:
        tag = a + "_to_" + b
        stats[tag] = contrast(x, terms[a], terms[b], NAMES)
        errors[tag] = spectra(sky[a], sky[b])
    if bands_data:
        add_bands(
            bands_data,
            NAMES,
            ids,
            x,
            sky,
            terms,
            {
                k: stats[k]
                for k in (
                    [key + "_to_tight" for key in costs]
                    if products or residual
                    else ("quintic_to_tight", "corrected_to_tight", "early64_to_tight")
                )
            },
        )
    live = trace[(trace[:, 0] >= log["start"]) & (trace[:, 0] <= log["end"])]
    return dict(
        stream_sha256=log["stream_sha256"],
        input_sha256=log["input_sha256"],
        device=log["device"],
        jax=log["jax"],
        positions=int(len(flat) * 16),
        rounds=ids.tolist(),
        peak_MiB=float(live[:, 1].max()),
        wall_s=log["end"] - log["start"],
        queue_s=log["queue"]["wall_s"],
        table=log["common"],
        **({"endpoint_thermal": log["endpoint_thermal"]} if residual else {}),
        class_control=worker,
        costs=costs,
        conditional_disco=conditional,
        angular_timing=angular_cost(log),
        comparisons=stats,
        spectra=errors,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "paired", "tight", "result"):
        p.add_argument(name, type=Path)
    p.add_argument("--bands-data", type=Path)
    a = p.parse_args()
    r = report(a.out, a.paired, a.tight, a.bands_data)
    a.result.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    for tag, one in r["comparisons"].items():
        print(tag, one["centered_rms"], one["parameters"]["h"]["shift_in_sd"])
