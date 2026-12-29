"""Replay real thermal inputs and coefficient construction before any GPU kernel."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import chain_groups, pipeline
from .paired import positions
from .stream import paired_background


def checksum(rows):
    return sha256(
        "".join(sha256(np.asarray(x).tobytes()).hexdigest() for x in rows).encode()
    ).hexdigest()


def compare(ref, serial, staged, leaves):
    """Require exact repeatability with one binary and record separate lowering effects."""
    diffs = []
    for j, (r, u, v) in enumerate(zip(ref, serial, staged, strict=True)):
        if not np.isfinite(r).all() or not np.isfinite(u).all():
            raise ArithmeticError("Invalid thermal data or perturbation input")
        np.testing.assert_array_equal(u, v)
        if j <= leaves:
            np.testing.assert_array_equal(r, u)
        if not np.array_equal(r, u):
            df = np.abs(r - u)
            diffs.append(
                dict(
                    leaf=j,
                    shape=list(u.shape),
                    changed=int(np.sum(df != 0)),
                    absolute=float(df.max()),
                    relative=float((df / np.maximum(abs(r), 1e-100)).max()),
                )
            )
    if checksum(serial) != checksum(staged):
        raise ArithmeticError("The ordered callback changed bits")
    return dict(
        elements=sum(v.size for v in staged), hash=checksum(staged), pure_callback_differences=diffs
    )


def run(path, out):
    from atomic_rates import specialize
    from boltzmann import prepare, stages
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces

    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("Use CPU with x64 enabled")
    rows = positions(path, 27, 4)[1].reshape(-1, 27)[:48, :6].reshape(3, 16, 6)
    seeds = Path(__file__).parents[1] / "stage/points.json"
    x = jnp.asarray(json.loads(seeds.read_text())["seed_x"])[:, :6]
    m = specialize(
        prepare(
            x,
            grid="sparse",
            implicit_jvp="shared",
            indexed_saves=True,
            compact_history=True,
            row_major=True,
        )
    )
    _, (native, _, _) = stages(m, map_recombination=True, late_tau=True, integral_order=4)
    pack = pipeline.prepare_pairs(lambda x: x, interfaces(m.PE, Grid())[0])

    def consume(y, h):
        physical, _ = pack(h)
        return (
            y[:, None, :],
            *(x.reshape(len(y), -1) for x in jax.tree.leaves(h)),
            *(jnp.swapaxes(x, 0, 1) for x in physical),
        )

    result = {
        "device": "cpu",
        "pairs": 4,
        "lanes": 2,
        "rows": 48,
        "input_hash": checksum(rows),
        "tests": [],
    }
    for dual in (False, True):
        with chain_groups.Ahead() as ahead:
            host, config = paired_background(
                native, jnp.asarray(rows[0, :8]), dual=dual, workers=2, ahead=ahead
            )
            pure = jax.jit(lambda x: chain_groups.evaluate(x, host, consume, 2))
            ordered = jax.jit(lambda x: chain_groups.evaluate(x, host, consume, 2, prefetch=True))
            records = []
            for i, x in enumerate(rows):
                ref = jax.device_get(pure(x))
                ahead.configure(False)
                a = jax.device_get(ordered(x))
                ahead.configure(True)
                b = jax.device_get(ordered(x))
                records.append(compare(ref, a, b, config["leaves"]))
                print("Synchronized inputs", dual, i, records[-1]["hash"], flush=True)
                del a, b, ref
            result["tests"].append(
                dict(dual=dual, host=config, inputs=records, stats=ahead.counters)
            )
    out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.positions, args.output)
