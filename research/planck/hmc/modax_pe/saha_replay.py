"""Time the two HyRex schedules using the entire force background and perturbation inputs."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from atomic_rates import specialize
from boltzmann import prepare, stages
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from .paired import positions
from .saha import activate


def discrepancies(left, right):
    error = 0.0
    changed = size = 0
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Host layout changed")
        if not jnp.issubdtype(a.dtype, jnp.inexact):
            np.testing.assert_array_equal(a, b)
            continue
        x, y = np.asarray(a), np.asarray(b)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ArithmeticError("Invalid chemical history or perturbation input")
        size += x.size
        changed += int(np.count_nonzero(x != y))
        error = max(error, float(np.max(np.abs(y - x) / (1 + np.abs(x)), initial=0)))
    return {"size": size, "changed": changed, "scaled": error}


def solve(path, output, *, optical=False):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use CPU and x64")
    rows = positions(path, 27, 4)[1].reshape(-1, 27)[:48, :6].reshape(24, 2, 6)
    seeds = Path(__file__).parents[1] / "stage/points.json"
    model = specialize(
        prepare(
            jnp.asarray(json.loads(seeds.read_text())["seed_x"])[:, :6],
            grid="sparse",
            implicit_jvp="shared",
            indexed_saves=True,
            compact_history=True,
            row_major=True,
        )
    )
    encode, _ = interfaces(model.PE, Grid())

    def make(m):
        return stages(m, map_recombination=True, late_tau=True, integral_order=4)[1][0]

    panels = make(activate(model))
    if optical:
        schedules = {"four": panels, "tau": partial(panels, tau_only=True)}
    else:
        schedules = {"serial": make(model), "panels": panels}

    def measure(name, x):
        t = perf_counter()
        result = jax.block_until_ready(schedules[name](x, True))
        return result, perf_counter() - t

    report = {
        "jax": jax.__version__,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cold": {},
        "times": [],
        "errors": {},
    }
    for name in schedules:
        _, report["cold"][name] = measure(name, jnp.asarray(rows[0]))
        print("First", name, report["cold"][name], flush=True)
    for i, row in enumerate(rows):
        x = jax.block_until_ready(jnp.asarray(row))
        values, times = {}, {}
        for name in schedules if i % 2 == 0 else reversed(schedules):
            values[name], times[name] = measure(name, x)
        report["times"].append(times)

        def fields(name):
            v = values[name]
            primal, directions = v[:2]
            packed = jax.block_until_ready(encode(*v[:2]))
            if name == "four":
                directions = jax.tree.map(lambda x: x[3:], directions)
                packed = tuple(jnp.concatenate((x[:1], x[4:])) for x in packed)
            return (primal, directions, *packed)

        keys = ("values", "directions", "tables", "starts", "cuts", "initial", "times")
        for k, a, b in zip(keys, *(fields(name) for name in schedules), strict=True):
            item = discrepancies(a, b)
            target = report["errors"].setdefault(k, {"size": 0, "changed": 0, "scaled": 0})
            for key in ("size", "changed"):
                target[key] += item[key]
            target["scaled"] = max(target["scaled"], item["scaled"])
        print("Pair", i, times, flush=True)
    a, b = (np.array([v[k] for v in report["times"]]) for k in schedules)
    report["median_s"] = [float(np.median(t)) for t in (a, b)]
    report["median_ratio"] = float(np.median(a / b))
    report["faster_pairs"] = int(np.sum(a > b))
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("positions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--optical", action="store_true")
    options = p.parse_args()
    solve(options.positions, options.output, optical=options.optical)
