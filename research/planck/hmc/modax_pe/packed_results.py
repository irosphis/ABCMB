"""Recompute the paired physical checks and timings from an extracted optical trial."""

import argparse
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry

from . import band_force, packed_trial, response_width
from .measure import digest
from .residual_record import PARAMETERS, SCORES, read
from .same_board import monitor
from .warp_cost import verify


def rescore(saved, arm):
    expected = {f"packed/{arm}_{i:03d}.npz" for i in range(band_force.SIZE)}
    if (
        saved["count"] != 48
        or tuple(saved["components"]) != SCORES
        or set(saved["files"]) != expected
        or any(v["n"] != 8 for v in saved["files"].values())
    ):
        raise ValueError("Expected one independent adapter check per physical row")
    values = np.array([v["max_abs"] for v in saved["files"].values()])
    if (
        values.shape != (6, 4)
        or not np.isfinite(values).all()
        or not np.all((values >= 0) & (values <= 1e-8))
    ):
        raise ArithmeticError("Inspect CPU adapter differences")
    np.testing.assert_array_equal(saved["max_abs"], values.max(0))
    return saved["max_abs"]


def inspect_width(width, work):
    """Count padding with the work arrays independently saved by the two optical arms."""
    if "skipped" in width:
        return dict(preflight=width["preflight"], skipped=width["skipped"])
    if len(width["groups"]) != 3:
        raise ValueError("Incomplete 16-row comparison")
    slots = {}
    costs = {}
    for label, n in (("eight", 8), ("sixteen", 16)):
        counts, times = [], []
        for i, group in enumerate(width["groups"]):
            order = ["eight", "sixteen"][:: (-1 if i % 2 else 1)]
            expected = response_width.counts(np.concatenate(work[2 * i : 2 * i + 2]), n)
            if group["order"] != order + order[::-1] or group[label] != expected:
                raise ValueError("Width trial and saved trajectory counts disagree")
            counts.append(expected["warp_slots"])
            times.append(group["seconds"][label])
        dt = np.array(times)
        if dt.shape != (3, 2) or not np.isfinite(dt).all() or dt.min() <= 0:
            raise ValueError("Invalid width timing")
        slots[label] = np.sum(counts, axis=0).tolist()
        costs[label] = float(dt.mean())
        np.testing.assert_allclose(costs[label], width["mean_s"][label], rtol=1e-12)
    exact = all(
        group["exact"] and group["history_sha256"]["eight"] == group["history_sha256"]["sixteen"]
        for group in width["groups"]
    )
    return dict(
        exact=exact,
        slots=slots,
        mean_s=costs,
        ratio=costs["eight"] / costs["sixteen"],
        relative_slots=sum(slots["sixteen"]) / sum(slots["eight"]),
        first_s=width["first_s"],
        preflight=width["preflight"],
    )


def evaluate(out, results):
    folder = out / "packed"
    log = read(folder / "summary.json")
    arms = {"packed-columns": ("standard", "packed"), "reduced-sources": ("packed", "sources")}[
        log["name"]
    ]
    if (
        tuple(log["names"][:6]) != PARAMETERS
        or log["batch"] != 8
        or log["input_sha256"] != band_force.MATCHED
        or log["components"] != ["Plik", "Commander", "SimAll", "prior"]
        or log["smooth_terms"] != [0, 1, 3]
        or log["lens_reconstruction"]
        or not log["options"]["passive_tau"]
        or log["controller"] != "weighted_response"
        or log["kernel"].get("shared_steps")
        or log["kernel"].get("lane_saves")
        or len(log["calls"]) != band_force.SIZE
        or log["end"] < log["physical_end"]
    ):
        raise ValueError("Expected the anchored 164-mode Planck response trial")
    scales = np.asarray(log["scales"])
    if scales.shape != (27,) or not np.isfinite(scales).all() or np.min(scales) <= 0:
        raise ValueError("Invalid physical units")
    checks, positions, work = [], [], []
    for i in range(band_force.SIZE):
        pair = []
        for label in arms:
            with np.load(folder / f"{label}_{i:03d}.npz") as item:
                values = dict(item)
                band_force.validate(*(values[k] for k in ("c", "parts", "grad", "stats")))
                verify(values["stats"], values["work"], 500)
                pair.append(values)
        a, b = pair
        for key in ("rows", "recorded", "stats", "work"):
            np.testing.assert_array_equal(a[key], b[key])
        positions.append(a["rows"])
        work.append(a["work"])
        measured = packed_trial.compare(a, b, scales)
        for key, x in measured.items():
            np.testing.assert_allclose(
                x, log["calls"][str(i)]["checks"][key], rtol=1e-9, atol=1e-13
            )
        if i == 0:
            analytic = b["grad"][0, :6] * scales[:6]
        checks.append(measured)
    if digest(np.stack(positions)) != band_force.MATCHED:
        raise ValueError("Inputs differ from the matched position set")
    for test, radius in zip(log["finite_differences"], band_force.STEPS, strict=True):
        if test["radius"] != radius:
            raise ValueError("Inconsistent finite difference scale")
        np.testing.assert_allclose(test["analytic"], analytic, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(
            test["relative"],
            band_force.relative(analytic, np.array(test["numerical"])),
            rtol=1e-9,
            atol=1e-13,
        )
    times = packed_trial.summary(log["calls"], arms)
    for key, actual in times.items():
        np.testing.assert_allclose(log["comparison"][key], actual, rtol=1e-9, atol=1e-13)
    maxima = {
        k: np.max([item[k] for item in checks], axis=0).tolist()
        for k in (
            "sky_max_abs_dl",
            "component_max_abs",
            "force_scaled_max_abs",
            "nuisance_relative",
        )
    }
    samples = telemetry(out / "gpu_samples.csv")
    record = dict(
        trial=log["name"],
        arms=arms,
        device=log["device"],
        packages=log["packages"],
        jax=log["jax"],
        names=log["names"],
        scales=scales.tolist(),
        positions=48,
        batch=8,
        input_sha256=log["input_sha256"],
        waves=log["evolution_profile"]["waves"],
        component_order=log["components"],
        spectrum_order=["TT", "EE", "BB", "TE"],
        warm_groups=[3, 4, 5, 6],
        comparison=times,
        maxima=maxima,
        memory_bytes=log["memory_bytes"],
        first_group_s=log["calls"]["0"]["timings_s"],
        groups_s=[row["timings_s"] for row in (log["calls"][str(i)] for i in range(6))],
        hardware=monitor(samples, [(log["start"], log["physical_end"])]),
        hardware_all=monitor(samples, [(log["start"], log["end"])]),
        cobaya={arm: rescore(read(results / f"{arm}-cobaya.json"), arm) for arm in arms},
        finite_differences=log["finite_differences"],
    )
    if "response_width" in log:
        record["width"] = inspect_width(log["response_width"], work)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "results", "report"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    detail = evaluate(args.out, args.results)
    args.report.write_text(json.dumps(detail, indent=2, allow_nan=False) + "\n")
    print(detail["comparison"])
