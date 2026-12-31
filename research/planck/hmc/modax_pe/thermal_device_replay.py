"""Compare full-batch ABCMB thermal histories with CPU pairs at matched physical inputs.

Stop at the perturbation input arrays. Exclude evolution, projection and
sampling. Both methods receive omega_b, omega_c, h, tau, logA and n_s.
"""

import argparse
from importlib.metadata import version
from itertools import permutations
import json
import os
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from atomic_rates import specialize
from boltzmann import prepare
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from .endpoint_batch import read
from .pipeline import prepare_pairs
from .saha_replay import discrepancies
from .stream import paired_background
from .thermal_device import build
from .thermal_value_replay import FIELDS, KEYS
from .thermal_values import producer


def timed(fn, *args):
    start = perf_counter()
    result = jax.block_until_ready(fn(*args))
    return result, perf_counter() - start


def model_at(rows):
    return specialize(
        prepare(
            rows[:2],
            grid="sparse",
            implicit_jvp="shared",
            indexed_saves=True,
            compact_history=True,
            row_major=True,
            external_ode=True,
        )
    )


def compare(errors, name, base, test):
    delta = discrepancies(base, test)
    rec = errors.setdefault(name, dict(size=0, changed=0, scaled=0.0))
    rec["size"] += delta["size"]
    rec["changed"] += delta["changed"]
    rec["scaled"] = max(rec["scaled"], delta["scaled"])
    if name == "cuts":
        a, b = np.asarray(base), np.asarray(test)
        rec["max_abs"] = max(rec.get("max_abs", 0.0), float(abs(a - b).max()))
        rec["activation_changes"] = rec.get("activation_changes", 0) + int(
            np.sum((a == 1) != (b == 1))
        )


def audit(errors, reference, candidate):
    for key, a, b in zip(KEYS, reference[0], candidate[0], strict=True):
        compare(errors, key, a, b)
    # Also check quantities used for line-of-sight projection.
    x, y = reference[1][0][0], candidate[1][0][0]
    for field in FIELDS:
        compare(errors, field, getattr(x, field), getattr(y, field))


def write(out, record):
    tmp = out.with_suffix(".part")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)


def order(i, compare):
    if compare:
        schedules = tuple(permutations(range(3)))
        return schedules[(max(i, 1) - 1) % len(schedules)]
    return (0, 1) if i % 2 == 0 else (1, 0)


def executable_info(func, selected):
    compiled = func.lower(selected).compile()
    text = compiled.as_text() or ""
    return dict(
        python_callback_lines=sum(
            "custom-call" in line and "python" in line.lower() for line in text.splitlines()
        ),
        device_while_ops=text.count(" while("),
        temporary_bytes=compiled.memory_analysis().temp_size_in_bytes,
    )


def run(path, out, *, groups, parallel_saves=False, compare_saves=False):
    if compare_saves and (parallel_saves or groups % 6):
        raise ValueError("Use complete cycles of the six three-method permutations")
    xs, _, _, src = read(path, population=True)
    if not 2 <= groups <= len(xs) - 1 or not jax.config.x64_enabled:
        raise ValueError("Need the x64 environment and held-out 16-position groups")
    # Preselect complete groups without looking at their thermal times.
    ids = np.r_[0, np.linspace(1, len(xs) - 1, groups, dtype=int)]
    x = np.ascontiguousarray(xs[ids, :, :6])
    width = x.shape[1]
    cpu = jax.devices("cpu")[0]
    device = jax.devices()[0]
    record = dict(
        device=device.device_kind,
        parallel_saves=parallel_saves,
        compare_saves=compare_saves,
        backend=device.platform,
        groups=ids.tolist(),
        width=width,
        stream_sha256=src,
        workers=2,
        cpu=next(
            (
                line.split(":", 1)[-1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "unknown",
        ),
        cpu_threads=len(os.sched_getaffinity(0)),
        versions={k: version(k) for k in ("jax", "jaxlib", "lineax", "diffrax", "hyrexy")},
        warm=[],
        errors={},
    )
    with jax.default_device(cpu):
        model, record["model_s"] = timed(model_at, jnp.asarray(x[0]))
        start = perf_counter()
        native = producer(model, "opacity", thermal_lu=True)
        (callback, unpack), record["layout"] = paired_background(
            native, x[0], dual=False, workers=2, split=True
        )
        record["cpu_setup_s"] = perf_counter() - start
        write(out, record)
        print("Host ready", record["layout"], record["cpu_setup_s"], flush=True)
    with jax.default_device(device):
        # Hold model constants on the selected device before constructing the program.
        resident = jax.tree.map(
            lambda a: jax.device_put(a, device) if isinstance(a, (np.ndarray, jax.Array)) else a,
            model,
        )
        wide = build(resident, width, parallel_saves=parallel_saves)
        if compare_saves:
            faster = build(resident, width, parallel_saves=True)
            record["deferred_errors"] = {}
            record["order"] = []
        encode, _ = interfaces(resident.PE, Grid())
        finish = prepare_pairs(lambda y: y, encode)

        @jax.jit
        def readback(packed):
            return unpack(packed)

        def pair(rows):
            # Include the complete host request, packing and transfer back
            # to the selected device. No GPU synchronization in a host timer.
            start = perf_counter()
            x_cpu = np.asarray(rows)
            outbound = perf_counter() - start
            host, thermal = timed(callback, x_cpu)
            start = perf_counter()
            output = jax.block_until_ready(readback(jax.device_put(host, device)))
            return output, dict(
                cpu_s=thermal, rows_to_cpu_s=outbound, copy_unpack_s=perf_counter() - start
            )

        def parallel(rows):
            output, elapsed = timed(wide, rows)
            return output, dict(wide_s=elapsed)

        def deferred(rows):
            output, elapsed = timed(faster, rows)
            return output, dict(deferred_s=elapsed)

        functions = (pair, parallel, deferred)
        for i, rows in enumerate(x):
            selected = jax.block_until_ready(jax.device_put(rows, device))
            stats = {}
            packed = {}
            for j in order(i, compare_saves):
                stage, measure = functions[j](selected)
                stats.update(measure)
                packed[j], stats[("cpu_encode_s", "wide_encode_s", "deferred_encode_s")[j]] = timed(
                    finish, stage
                )
                if any(a.devices() != {device} for a in jax.tree.leaves((stage, packed[j]))):
                    raise RuntimeError("Physical arrays escaped the selected device")
                del stage
                if i == 0:
                    print("First", j, stats, flush=True)
            audit(record["errors"], packed[0], packed[1])
            if compare_saves:
                audit(record["deferred_errors"], packed[0], packed[2])
                record["order"].append(order(i, True))
            if i == 0:
                record["cold"] = stats
                record["executable"] = executable_info(wide, selected)
                if compare_saves:
                    record["deferred_executable"] = executable_info(faster, selected)
            else:
                record["warm"].append(stats)
            write(out, record)
            print("Group", int(ids[i]), stats, flush=True)

    data = record["warm"]
    medians = {k: float(np.median([t[k] for t in data])) for k in data[0]}
    left = np.array(
        [r["rows_to_cpu_s"] + r["cpu_s"] + r["copy_unpack_s"] + r["cpu_encode_s"] for r in data]
    )
    right = np.array([r["wide_s"] + r["wide_encode_s"] for r in data])
    record.update(
        medians_s=medians,
        combined_s=dict(cpu=float(np.median(left)), wide=float(np.median(right))),
        paired_median=float(np.median(left / right)),
        faster_wide=int(np.sum(right < left)),
    )
    if compare_saves:
        shifted = np.array([r["deferred_s"] + r["deferred_encode_s"] for r in data])
        record["combined_s"]["deferred"] = float(np.median(shifted))
        record["deferred_paired"] = dict(
            relative_to_cpu=float(np.median(left / shifted)),
            relative_to_wide=float(np.median(right / shifted)),
            faster_than_cpu=int(np.sum(shifted < left)),
            faster_than_wide=int(np.sum(shifted < right)),
        )
    record["peak_bytes"] = (device.memory_stats() or {}).get("peak_bytes_in_use")
    write(out, record)
    print(
        "Completed",
        record["combined_s"],
        record["paired_median"],
        record["errors"]["cuts"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument(
        "--parallel-saves",
        action="store_true",
        help="Batch the resident dense evaluations after each adaptive solve",
    )
    parser.add_argument(
        "--compare-saves",
        action="store_true",
        help="Run both resident schedules and CPU pairs in balanced order",
    )
    args = parser.parse_args()
    run(
        args.input,
        args.output,
        groups=args.groups,
        parallel_saves=args.parallel_saves,
        compare_saves=args.compare_saves,
    )
