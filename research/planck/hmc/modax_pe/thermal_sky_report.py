"""Audit paired chemistry histories at fixed positions, restoring the chain axes."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from forward.class_anchor import TIGHT
from projection import compact_projector, ray_bands
from reference.compare_resolution import class_run, meta, rows
from reference.cost import telemetry
from reference.paired_endpoints import contrast
from reference.samples import NAMES, read_json

from . import growth_replay
from .common_endpoints import FIDUCIAL
from .common_report import spectra
from .endpoint_batch import validate_rows
from .endpoint_resolution import load_run
from .measure import digest
from .optics_record import ratio
from .phase_precision import policy
from .primary_replay import WARMUP
from .thermal_sky import CLOCK_METHODS, METHODS, SCOPES, order
from .thermal_values import endpoint_settings


def methods_for(log):
    names = set(log["methods"])
    if names == set(METHODS):
        return METHODS
    if names == set(CLOCK_METHODS):
        return CLOCK_METHODS
    raise ValueError("Unexpected chemistry methods")


def check(folder, log, flat, ids, source):
    methods = methods_for(log)
    if (
        log["name"] != "thermal-sky"
        or log["components"] != ["Plik", "Commander", "SimAll", "prior"]
        or log["stream_sha256"] != source
        or log["input_sha256"] != digest(flat)
        or log["names"] != NAMES
        or log["completed"] != len(flat)
        or len(log["calls"]) != len(flat)
        or log["batch"] != 16
        or log["precision"] != policy("sss")
        or log["lens_reconstruction"]
        or not log["atomic_rates"]
        or not log["external_ode"]
        or log["refinement"].get("ceiling_scope") != "growth"
        or log["refinement"]["max_step"] != 0.03
        or log["options"]["nominal"]["tighten"] != 1.0
    ):
        raise ValueError("Unexpected endpoint, data or input positions")
    np.testing.assert_array_equal(ids, log["rounds"])
    for name in methods:
        spec = log["methods"][name]
        grid = spec["common"]
        growth_replay.check(dict(log, common=grid))
        rule = grid["time_projection"]
        expected = ray_bands.metadata(grid["tiles"], rule["ranges"], rule["clock"], cmb=148)
        if (
            spec["endpoint_thermal"]
            != endpoint_settings(
                opacity=True, thermal_lu=True, batch_width=8, thermal_rodas=SCOPES[name]
            )
            or grid["storage"] != "float32"
            or grid["compact_lensing"] != compact_projector.metadata()
            or any(grid[k] != v for k, v in expected.items())
            or grid["long_count"] != 0
        ):
            raise ValueError("Inconsistent endpoint chemistry or optical settings")
        with np.load(folder / f"reference_{name}.npz", allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["rows"], FIDUCIAL)
            if digest((ref["chi"], ref["measure"])) != spec["reference_sha256"]:
                raise ValueError("Changed fiducial geometry")
        for j in range(len(flat)):
            record = log["calls"][str(j)]
            call = record[name]
            q = np.asarray(call["scale"])
            if (
                record["host_order"] != list(order(j))
                or q.shape != (16,)
                or not np.isfinite(q).all()
                or np.max(abs(q - 1)) > grid["schedule"]["margin"]
            ):
                raise ValueError("Invalid host ordering or radial support")
            with np.load(folder / f"{name}_{j:03d}.npz", allow_pickle=False) as data:
                if digest(data["stats"]) != call["status_sha256"]:
                    raise ValueError("Changed solver status")


def timing(log, skip, pair=METHODS[:2]):
    times = {}
    for key in pair:
        calls = [log["calls"][str(i)][key] for i in range(skip, log["completed"])]
        host = np.asarray([c["host_s"] for c in calls])
        if host.shape != (len(calls), 2) or not len(calls):
            raise ValueError("Expected two trials per warmed group")
        host = host.mean(axis=1)
        transfer, ode, project = np.array(
            [[c[k] for k in ("transfer_s", "ode_s", "project_score_s")] for c in calls]
        ).T
        times[key] = dict(
            host=host,
            transfer=transfer,
            ode=ode,
            projection=project,
            gpu=ode + project,
            serial=host + transfer + ode + project,
        )
    a, b = pair
    out = {}
    for stage in times[a]:
        l, r = times[a][stage], times[b][stage]
        if not np.isfinite((l, r)).all() or np.any(l <= 0) or np.any(r <= 0):
            raise ValueError("Invalid synchronized timing")
        out[stage] = dict(
            mean_s=[float(np.mean(x)) for x in (l, r)],
            median_s=[float(np.median(x)) for x in (l, r)],
            ratio=ratio(l, r),
        )
    return out


def report(out, control, tight):
    folder = out / "regimes"
    log = read_json(folder / "summary.json")
    base = meta(control)
    ids = np.arange(97, 378, 8)
    x, ref, _, d, parent = rows(control, ids, ("x", "cobaya", "sky", "abcmb"))
    flat, recorded = validate_rows(x, d, ids, population=True)
    check(folder, log, flat, ids, base["stream_sha256"])
    methods = methods_for(log)
    sky, terms, costs = {}, {}, {}
    for name in methods:
        c, parts, costs[name] = load_run(folder, log, name, flat, recorded, skip=WARMUP, modes=164)
        sky[name] = c.reshape(*x.shape[:2], 4, 2509)
        terms[name] = parts.reshape(*x.shape[:2], 3) - d[..., :3]
    sky["tight"], v, worker = class_run(tight, "tight", TIGHT, base, ids, parent, x, ref[..., 3])
    terms["tight"] = v - d[..., :3]
    stats, errors = {}, {}
    for a, b in combinations((*methods, "tight"), 2):
        tag = a + "_to_" + b
        stats[tag] = contrast(x, terms[a], terms[b], NAMES)
        errors[tag] = spectra(sky[a], sky[b])
    trace = telemetry(out / "gpu_samples.csv")
    live = trace[(trace[:, 0] >= log["start"]) & (trace[:, 0] <= log["end"])]
    if not len(live):
        raise ValueError("Missing GPU telemetry")
    extra = {}
    if methods == CLOCK_METHODS:
        from .clock_pairs import check as check_pairs

        extra["neighbours"] = check_pairs(folder, log, flat, recorded)
    return dict(
        **extra,
        stream_sha256=log["stream_sha256"],
        input_sha256=log["input_sha256"],
        positions=int(len(flat) * 16),
        rounds=ids.tolist(),
        device=log["device"],
        jax=log["jax"],
        packages=log["packages"],
        peak_MiB=float(live[:, 1].max()),
        wall_s=log["end"] - log["start"],
        warmup=WARMUP,
        order=methods,
        timing={a + "_to_" + b: timing(log, WARMUP, (a, b)) for a, b in combinations(methods, 2)},
        costs=costs,
        methods={
            name: {k: v for k, v in spec.items() if k != "common"}
            for name, spec in log["methods"].items()
        },
        class_control=worker,
        comparisons=stats,
        spectra=errors,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "paired", "tight", "result"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    r = report(a.out, a.paired, a.tight)
    a.result.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    for tag, timing_info in r["timing"].items():
        print(tag, "host", timing_info["host"])
    for tag, one in r["comparisons"].items():
        print(tag, one["centered_rms"], one["parameters"]["h"]["shift_in_sd"])
