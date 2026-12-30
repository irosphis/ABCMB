"""Compare the physical producer with and without native Kvaerno structure probing."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from atomic_rates import specialize
from boltzmann import prepare, stages
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from .measure import digest


def arrays_hash(tree):
    """Include dtypes, shapes and all bytes. Validate CPU residence before any conversion."""
    leaves = jax.tree.leaves(tree)
    h = hashlib.sha256()
    for v in leaves:
        if v.devices() != {jax.devices("cpu")[0]}:
            raise ValueError("A host producer materialized a device buffer")
        a = np.asarray(v)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite thermal input")
        h.update(str(a.shape).encode())
        h.update(a.dtype.str.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def run(positions, external, dual):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Run each host comparison in a separate x64 CPU process")
    with np.load(positions, allow_pickle=False) as z:
        x = np.ascontiguousarray(z["x"].reshape(-1, 27)[:16, :6])
    if x.shape != (16, 6) or not np.isfinite(x).all() or x.dtype != np.float64:
        raise ValueError("Require sixteen distinct six-dimensional physical positions")
    begin = perf_counter()
    model = prepare(
        x[:2],
        grid="sparse",
        implicit_jvp="shared",
        indexed_saves=True,
        compact_history=True,
        row_major=True,
        external_ode=external,
    )
    model = specialize(model)
    if (model.PE.jac_structure is None) != external:
        raise ValueError("Unexpected initialization path")
    _, (host, _, _) = stages(model, map_recombination=True, external_ode=external)
    encode, _ = interfaces(model.PE, Grid())
    log = {
        "external_ode": external,
        "dual": dual,
        "positions": digest(x),
        "waves": digest(model.PE.k_axis_perturbations),
        "model_s": perf_counter() - begin,
        "pairs": [],
    }
    print("Physical producer initialized", log["model_s"], flush=True)
    for i, pair in enumerate(x.reshape(8, 2, 6)):
        t = perf_counter()
        inputs = jax.block_until_ready(host(pair, dual))
        prepared = perf_counter()
        encoded = jax.block_until_ready(encode(*inputs[:2]))
        finished = perf_counter()
        log["pairs"].append(
            {
                "host_s": prepared - t,
                "encoding_s": finished - prepared,
                "host_sha256": arrays_hash(inputs),
                "ode_sha256": arrays_hash(encoded),
                "channels": [digest(v) for v in encoded],
            }
        )
        print(
            "Pair",
            i + 1,
            "host and encoding seconds",
            prepared - t,
            finished - prepared,
            flush=True,
        )
    return log


def check(control, external):
    if (
        control["external_ode"]
        or not external["external_ode"]
        or not all(control[k] == external[k] for k in ("positions", "waves", "dual"))
        or len(control["pairs"]) != 8
    ):
        raise ValueError("Use opposite layouts at the same physical inputs")
    for i, (a, b) in enumerate(zip(control["pairs"], external["pairs"], strict=True)):
        for k in ("host_sha256", "ode_sha256", "channels"):
            if a[k] != b[k]:
                raise ArithmeticError(f"Change in {k} on physical pair {i + 1}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("positions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--external", action="store_true")
    p.add_argument("--dual", action="store_true")
    p.add_argument("--control", type=Path)
    a = p.parse_args()
    r = run(a.positions, a.external, a.dual)
    if a.control:
        check(json.loads(a.control.read_text()), r)
    a.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
