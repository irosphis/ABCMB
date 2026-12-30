"""Compare original and retained CPU thermal pairs after two compiler releases."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from atomic_rates import specialize
from boltzmann import prepare, stages
from .bounded_build import retain_pair, retire
from .paired import positions
from .saha import activate


def checksum(data):
    leaves = jax.tree.leaves(data)
    h = hashlib.sha256()
    count = 0
    for y in leaves:
        x = np.asarray(y)
        if not np.all(np.isfinite(x)):
            raise ValueError("Nonfinite background")
        h.update(str((x.dtype, x.shape)).encode())
        h.update(x.tobytes())
        count += x.size
    if not count:
        raise ValueError("Empty background")
    return dict(leaves=len(leaves), elements=count, sha256=h.hexdigest())


def replay(path):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use CPU and x64")
    rows = positions(path, 27, 4)[1].reshape(-1, 27)[:6, :6].reshape(3, 2, 6)
    rows = jnp.asarray(rows)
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
    value = stages(model, map_recombination=True)[1][0]
    force = stages(activate(model), map_recombination=True, late_tau=True, integral_order=4)[1][0]
    variants = {
        "values": (value, False, False),
        "full": (force, True, False),
        "tau": (force, True, True),
    }
    report = dict(jax=jax.__version__, fixture=hashlib.sha256(path.read_bytes()).hexdigest())
    programs = {}
    for label, (fn, dual, tau) in variants.items():
        programs[label] = retain_pair(fn, rows[0], dual, tau_only=tau)
        report[label] = [checksum(fn(x, dual, tau_only=tau)) for x in rows[1:]]
        print("Prepared", label, flush=True)
    for i, x in enumerate(rows[1:]):
        retire(str(i), report)
        for label, (_, dual, _) in variants.items():
            if checksum(programs[label](x, dual)) != report[label][i]:
                raise ArithmeticError(f"Changed {label} background on pair {i}")
    report["matched"] = sum(map(len, (report[key] for key in variants)))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("positions", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(replay(args.positions), indent=2) + "\n")
