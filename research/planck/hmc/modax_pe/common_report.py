"""Audit changes of quadrature on the retained posterior, including the SimAll bins."""

import argparse
from itertools import permutations
import json
from pathlib import Path
import numpy as np

from forward.class_anchor import TIGHT
from reference.compare_resolution import class_run, meta, rows
from reference.cost import telemetry
from reference.paired_endpoints import contrast
from reference.samples import NAMES, read_json

from .common_endpoints import FIDUCIAL
from .endpoint_resolution import load_run
from .measure import digest
from .paired import add_bands


def clocks(log):
    sequence = [log["calls"][str(i)] for i in range(len(log["calls"]))]
    arms = tuple(sequence[0]["order"])
    if arms not in (
        ("moving", "common"),
        ("moving", "common", "storage32"),
        ("moving", "quintic", "weighted"),
    ):
        raise ValueError("Missing the moving control or unknown optical layout")
    schedule = list(permutations(arms))
    if len(sequence) <= 6 or (len(sequence) - 6) % len(schedule):
        raise ValueError("Incomplete set of alternating measurements")
    for i, row in enumerate(sequence):
        if tuple(row["order"]) != schedule[i % len(schedule)]:
            raise ValueError("Optical launch order changed")
        for key in arms:
            if any(row[k] != row[key][k] for k in ("ode_s", "trials", "rejected")):
                raise ValueError("All projections must use the same evolution")
    a = np.asarray([[q[name]["project_score_s"] for name in arms] for q in sequence[6:]])
    ode = np.asarray([q["ode_s"] for q in sequence[6:]])
    if not np.isfinite(a).all() or not np.all(a > 0) or not np.all(np.isfinite(ode) & (ode > 0)):
        raise ArithmeticError("Invalid optical or physical timer")
    speeds = {}
    for i, name in enumerate(arms):
        ratios = a[:, 0] / a[:, i]
        speeds[name] = dict(
            sky_ratio=float(a[:, 0].mean() / a[:, i].mean()),
            median_pair=float(np.median(ratios)),
            pair_range=[float(ratios.min()), float(ratios.max())],
            evolution_plus_sky_s=float(np.mean(ode + a[:, i])),
            evolution_plus_sky_ratio=float((ode + a[:, 0]).mean() / (ode + a[:, i]).mean()),
        )
    return speeds


def spectra(native, trial):
    """Relative TE uses the geometric mean of the TT and EE auto powers."""
    if native.shape != trial.shape or native.shape[-2:] != (4, 2509):
        raise ValueError("Require the full sequence of lensed spectra")
    delta = trial[..., 2:] - native[..., 2:]
    auto = native[..., :3, 2:]
    if not np.all(auto > 0) or not np.isfinite(delta).all():
        raise ArithmeticError("Check finite lensed powers and positive auto spectra")
    ell = np.arange(2, 2509)
    dl = ell * (ell + 1) / (2 * np.pi)
    report = {}
    for i, name in enumerate(("TT", "EE", "BB", "TE")):
        change = abs(delta[..., i, :])
        scale = auto[..., i, :] if i < 3 else np.sqrt(auto[..., 0, :] * auto[..., 1, :])
        report[name] = dict(
            max_abs_dl=float((change * dl).max()),
            max_fraction=float((change / scale).max()),
            rms_fraction=float(np.sqrt(np.mean((change / scale) ** 2))),
        )
    return report


def report(out, control, tight, bands_data=None):
    folder = out / "common"
    log = read_json(folder / "summary.json")
    base = meta(control)
    ids = np.arange(129, 506, 8)
    x, cpu, ref, original, d, parent = rows(control, ids, ("x", "c", "cobaya", "sky", "abcmb"))
    if (
        log["stream_sha256"] != base["stream_sha256"]
        or log["input_sha256"] != digest(x)
        or log["names"] != NAMES
        or log["batch"] != 16
        or log["completed"] != len(ids)
        or len(log["calls"]) != len(ids)
        or log["lens_reconstruction"]
        or not log["atomic_rates"]
        or log["options"]["nominal"]["tighten"] != 1.0
        or log["refinement"]["max_step"] != 0.03
    ):
        raise ValueError("Incomplete or incompatible physical run")
    np.testing.assert_array_equal(ids, log["rounds"])
    multipoles = "multipole_maps" in log
    with np.load(folder / "reference.npz", allow_pickle=False) as f:
        if multipoles:
            from projection.multipoles import matrix
            from abcmb.utils import bessel

            if log["width"] != 2 or log["precision"] != "FP64" or "common" in log:
                raise ValueError("Inconsistent moving-grid multipole comparison")
            nodes = np.asarray(bessel.table_ells(bessel.table_indices(2, 3762)))
            ell = np.arange(2, 3763)
            np.testing.assert_array_equal(f["nodes"], nodes)
            np.testing.assert_array_equal(f["ell"], ell)
            for name, degree, dl in (
                ("moving", 3, False),
                ("quintic", 5, False),
                ("weighted", 5, True),
            ):
                if digest(f[name]) != log["multipole_maps"][name]:
                    raise ValueError("Changed multipole operator")
                np.testing.assert_allclose(
                    f[name], matrix(nodes, ell, degree=degree, dl=dl), rtol=1e-11, atol=1e-13
                )
        else:
            if log["common"]["storage"] != "float64" or log["common"]["schedule"]["radials"] != 3:
                raise ValueError("Unexpected common table")
            np.testing.assert_array_equal(log["fiducial"], FIDUCIAL)
            np.testing.assert_array_equal(f["rows"], FIDUCIAL)
            if digest((f["chi"], f["measure"])) != log["reference_sha256"]:
                raise ValueError("Reference distances or quadrature coefficients changed")
    speed = clocks(log)
    sky = dict(retained=original)
    terms = dict(retained=np.zeros_like(d[..., :3]))
    costs = {}
    for name in speed:
        sky[name], values, costs[name] = load_run(folder, log, name, x, d)
        terms[name] = values - d[..., :3]
        for i in range(len(ids)):
            with np.load(folder / f"{name}_{i:03d}.npz", allow_pickle=False) as src:
                if digest(src["stats"]) != log["calls"][str(i)]["status_sha256"]:
                    raise ValueError("Physical status or adaptive counters changed")
    sky["tight"], v, worker = class_run(tight, "tight", TIGHT, base, ids, parent, x, ref[..., 3])
    terms["tight"] = v - d[..., :3]
    pairs = [("retained", "moving"), ("moving", "tight")]
    if multipoles:
        if set(speed) != {"moving", "quintic", "weighted"}:
            raise ValueError("Incomplete spline control")
        pairs.extend(
            [
                ("moving", "quintic"),
                ("moving", "weighted"),
                ("quintic", "weighted"),
                ("quintic", "tight"),
                ("weighted", "tight"),
            ]
        )
    else:
        pairs.extend([("moving", "common"), ("common", "tight")])
        if "storage32" in speed:
            pairs.extend([("common", "storage32"), ("moving", "storage32")])
    stats = {}
    residuals = {}
    for a, b in pairs:
        tag = a + "_to_" + b
        stats[tag] = contrast(x, terms[a], terms[b], NAMES)
        residuals[tag] = spectra(sky[a], sky[b])
    if bands_data:
        add_bands(
            bands_data,
            NAMES,
            ids,
            x,
            sky,
            terms,
            {
                k: v
                for k, v in stats.items()
                if k
                in (
                    "moving_to_common",
                    "common_to_storage32",
                    "moving_to_quintic",
                    "quintic_to_tight",
                    "weighted_to_tight",
                )
            },
        )
    trace = telemetry(out / "gpu_samples.csv")
    selected = trace[(trace[:, 0] >= log["start"]) & (trace[:, 0] <= log["end"])]
    return dict(
        stream_sha256=log["stream_sha256"],
        input_sha256=log["input_sha256"],
        device=log["device"],
        jax=log["jax"],
        positions=int(x.shape[0] * x.shape[1]),
        peak_MiB=float(selected[:, 1].max()),
        wall_s=log["end"] - log["start"],
        queue_s=log["queue"]["wall_s"],
        width=log["width"],
        **(
            dict(multipole_maps=log["multipole_maps"], moving=log["moving"])
            if multipoles
            else dict(common=log["common"], fiducial=log["fiducial"])
        ),
        setup={
            k: log[k]
            for k in ("moving_setup_s", "common_setup_s", "fiducial_s", "cast_s")
            if k in log
        },
        costs=costs,
        speed=speed,
        class_control=worker,
        comparisons=stats,
        spectra=residuals,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "control", "tight", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--bands-data", type=Path)
    args = p.parse_args()
    result = report(args.out, args.control, args.tight, args.bands_data)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for tag, s in result["comparisons"].items():
        print(tag, s["centered_rms"], s["changed_simall"], s["parameters"]["h"]["shift_in_sd"])
