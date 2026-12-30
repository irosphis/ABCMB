"""Isolate CPU changes to value-only thermal histories on replayed physical rows."""

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
import platform

import jax
import jax.numpy as jnp
import numpy as np
from atomic_rates import specialize
from boltzmann import prepare
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from .endpoint_batch import read
from .measure import measured
from .saha_replay import discrepancies
from .thermal_values import producer

FIELDS = (
    "tau_tab",
    "expmkappa_tab",
    "z_reion",
    "lna_rec",
    "rA_rec",
    "lna_transfer_start",
    "lna_visibility_stop",
)
KEYS = ("tables", "starts", "cuts", "initial", "times")


def rows(path):
    x, _, _, source = read(path, population=True)
    # One pair from each 16-row group. Spread pairs over all 32 chain indices.
    y = x.reshape(len(x), 8, 2, 27)
    return y[np.arange(len(y)), np.arange(len(y)) // 2 % 8, :, :6], source


def compare(data, out):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Requires x64 and CPU")
    y, source = rows(data)
    y = jnp.asarray(y)
    model = specialize(
        prepare(
            y[0],
            grid="sparse",
            implicit_jvp="shared",
            indexed_saves=True,
            compact_history=True,
            row_major=True,
            external_ode=True,
        )
    )
    encode, _ = interfaces(model.PE, Grid())
    tasks = {k: producer(model, k) for k in ("native", "panels", "opacity", "cells")}
    report = dict(
        stream_sha256=source,
        input_sha256=hashlib.sha256(np.asarray(y).tobytes()).hexdigest(),
        jax=jax.__version__,
        platform=platform.machine(),
        pairs=len(y),
        first_s={},
        times=[],
        errors={},
    )
    for k, run in tasks.items():
        _, elapsed = measured(run, y[0], False)
        report["first_s"][k] = elapsed
        print("First call", k, elapsed, flush=True)

    def fields(result):
        z, dz, _ = result
        packs = jax.block_until_ready(encode(z, dz))
        return {**{k: getattr(z[0], k) for k in FIELDS}, **dict(zip(KEYS, packs, strict=True))}

    orders = tuple(permutations(tasks))
    for i, pair in enumerate(y):
        values = {}
        timing = {}
        for k in orders[i % len(orders)]:
            values[k], timing[k] = measured(tasks[k], pair, False)
        report["times"].append(timing)
        records = {k: fields(v) for k, v in values.items()}
        for base, trial in (
            ("native", "panels"),
            ("panels", "opacity"),
            ("native", "opacity"),
            ("opacity", "cells"),
            ("native", "cells"),
        ):
            error = report["errors"].setdefault(base + "_to_" + trial, {})
            for k, x in records[base].items():
                delta = discrepancies(x, records[trial][k])
                target = error.setdefault(k, dict(size=0, changed=0, scaled=0.0))
                for label in ("size", "changed"):
                    target[label] += delta[label]
                target["scaled"] = max(target["scaled"], delta["scaled"])
                if k == "cuts":
                    a, b = map(np.asarray, (x, records[trial][k]))
                    target["max_absolute_change"] = max(
                        target.get("max_absolute_change", 0.0), float(np.max(np.abs(b - a)))
                    )
                    target["changed_active_set"] = target.get("changed_active_set", 0) + int(
                        ((a == 1) != (b == 1)).sum()
                    )
        if not (i + 1) % 12:
            print("Checked", i + 1, len(y), flush=True)
    t = np.array([[a[k] for k in tasks] for a in report["times"]])
    report["warm"] = {
        k: dict(
            median_s=float(np.median(dt)),
            mean_s=float(np.mean(dt)),
            ratio=float(np.median(t[:, 0] / dt)),
            faster=int((t[:, 0] > dt).sum()),
        )
        for k, dt in zip(tasks, t.T, strict=True)
    }
    out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["warm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    compare(options.input, options.out)
