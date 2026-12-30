"""Replay a packed pair of real ABCMB backgrounds and report per-phase work."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import time

import jax
import numpy as np

from . import events, evolution, radiation_time, work_counts
from .step_limit import describe


FIELDS = ("table", "start", "cut", "initial", "saves")


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def configure(axis, original_quotients=False, unrolled=False):
    if axis not in ("log", "radiation", "horizon"):
        raise ValueError("Unknown integration variable")
    if original_quotients and axis != "log":
        raise ValueError("Use the original FP64 quotients with log scale factor")
    return evolution.Options(
        compact=True,
        early_system=True,
        drop_frozen=True,
        max_directions_per_thread=1,
        stage_loop=not unrolled,
        fused=unrolled,
        scan_phases=True,
        split_quotients=not original_quotients,
        time_axis=axis,
    )


def report(inputs, result, settings):
    """Rebuild the physical edges independently of any inversion of the new clock."""
    table, start, cut, _, _ = tuple(inputs[key] for key in FIELDS)
    waves = inputs["k"]
    h, status, work = result
    if h.shape != (5, 2, len(waves), 500, 25) or not np.isfinite(h).all():
        raise ArithmeticError("Incomplete physical output")
    if np.any(status[..., 0]) or not np.all(status[..., 3] == 500):
        raise ArithmeticError("Invalid trajectories or skipped physical outputs")
    np.testing.assert_array_equal(status[..., 1], work[..., 2].sum(-1))
    np.testing.assert_array_equal(status[..., 2], work[..., 1].sum(-1))
    bounds, valid = events.boundaries(
        events.nodes(table, settings.rate), waves, start, cut, settings.rate
    )
    if not np.all(valid):
        raise ArithmeticError("Invalid switch ordering")
    edges = np.array([b[0] for b in bounds])
    if settings.time_axis != "log":
        edges = np.asarray(radiation_time.coordinate(edges, settings.time_axis))
    config = describe()
    first = None
    if config.get("ceiling_scope") == "source_window":
        first = inputs["saves"][0, :, 0]
        if settings.time_axis != "log":
            first = radiation_time.coordinate(first, settings.time_axis)
    if settings.window_control:
        if work.shape[-1] != 6 + int(settings.passive_tau):
            raise ValueError("Missing independent follower counts")
        costs = work_counts.floor(edges, work[..., :3], config["max_step"])
        costs["follower"] = work_counts.floor(
            edges,
            work[..., 3:6],
            config["max_step"],
            first_save=inputs["saves"][0, :, 0],
            uncapped={"hierarchy": 2, "followers": 4}.get(config.get("ceiling_scope"), 0),
        )
        baseline = work[..., 2] + 3 * work[..., 5]
        skipped = work[..., 6] if settings.passive_tau else np.zeros_like(baseline)
        if np.any((skipped < 0) | (skipped > work[..., 5])):
            raise ValueError("Impossible avoided work")
        costs["attempts_all_copies"] = int((baseline - skipped).sum())
        costs["skipped_by_phase"] = skipped.sum(axis=(0, 1)).tolist()
    else:
        costs = work_counts.floor(edges, work, config["max_step"], first_save=first)
    return dict(
        options=asdict(settings),
        kernel=config,
        work=costs,
        inputs_sha256={k: digest(inputs[k]) for k in (*FIELDS, "k")},
        values=h.size,
        history_sha256=digest(h),
    )


def run(
    inputs,
    output,
    axis,
    original_quotients=False,
    anchored=False,
    unrolled=False,
    merge_saves=False,
    passive_tau=False,
):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Run this host control on a CPU with x64 enabled")
    if describe()["max_step"] != 0.03:
        raise ValueError("Use the modax_pe.step_limit overlay at 0.03")
    with np.load(inputs, allow_pickle=False) as f:
        packed = {name: jax.device_put(f[name]) for name in FIELDS}
        packed["k"] = f["k"]
    options = replace(configure(axis, original_quotients, unrolled), merge_saves=merge_saves)
    if describe().get("stage_storage") and not unrolled:
        raise ValueError("The direct stage solve requires --unrolled")
    if anchored:
        if describe().get("ceiling_scope") not in (
            "source_window",
            "probe",
            "followers",
            "hierarchy",
        ):
            raise ValueError("An anchor needs the adaptive prefix overlay")
        options = replace(options, window_control=True)
    if describe().get("ceiling_scope") in ("followers", "hierarchy") and (
        not anchored or axis != "log"
    ):
        raise ValueError("Adaptive followers require the four-copy physical anchor")
    if passive_tau:
        options = replace(options, passive_tau=True)
    values = tuple(packed[k] for k in FIELDS)
    t0 = time.perf_counter()
    exe = jax.jit(evolution.solve(packed["k"], 2, options)).lower(*values).compile()
    t1 = time.perf_counter()
    results = jax.device_get(exe(*values))
    t2 = time.perf_counter()
    meta = report(packed, results, options)
    meta.update(
        compile_s=t1 - t0, first_s=t2 - t1, temp_bytes=exe.memory_analysis().temp_size_in_bytes
    )
    h, status, work = results
    np.savez(output.with_suffix(".npz"), h=h, status=status, work=work)
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(meta["work"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--axis", choices=["log", "radiation", "horizon"], required=True)
    cli.add_argument(
        "--original-quotients", action="store_true", help="Reproduce the FP64 interval comparison"
    )
    cli.add_argument("--unrolled", action="store_true")
    cli.add_argument("--anchored", action="store_true")
    cli.add_argument("--merge-saves", action="store_true")
    cli.add_argument("--passive-tau", action="store_true")
    run(**vars(cli.parse_args()))
