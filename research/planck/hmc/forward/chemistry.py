"""Compare both CPU backgrounds on identical parameter pairs before CUDA transfer."""

import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from atomic_rates import specialize
from boltzmann import prepare, stages
from common import fixture, snapshot
from recombination import norms


def measure(fn, x, diff):
    jax.block_until_ready(x)
    t = time.perf_counter()
    u = time.process_time()
    y = jax.block_until_ready(fn(x, diff))
    return y, dict(wall_s=time.perf_counter()-t, cpu_s=time.process_time()-u)


def compare(a, b):
    report = norms(a, b)
    for key in ("lna_xe_tab", "lna_Tm_tab", "xe_tab", "Tm_tab", "z_reion", "lna_rec"):
        arr = [getattr(y[0], key) for y in (a, b)]
        x, y = [np.asarray(getattr(z, "arr", z)) for z in arr]
        finite = np.isfinite(x)
        dx = x[finite]-y[finite]
        report[key] = dict(max_abs=float(np.max(abs(dx), initial=0.)),
                           rms=float(np.sqrt(np.mean(dx**2))) if dx.size else None)
    return report


def run(out, model=None, forward_only=False):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use CPU and FP64")
    rows = jnp.asarray(fixture()[:, :, :6])
    if model is None:
        model = prepare(rows[0], grid="sparse", implicit_jvp="shared", indexed_saves=True,
                        compact_history=True, row_major=True)
    engines = {"native": model, "specialized": specialize(model)}
    functions = {k: stages(m, map_recombination=True)[1][0] for k, m in engines.items()}
    report = dict(jax=jax.__version__, passes={})
    for diff in ([False] if forward_only else [False, True]):
        label = "dual" if diff else "primal"
        dest = report["passes"][label] = []
        for i, pair in enumerate(rows):
            item, values = dict(index=i), {}
            for k in (functions if i % 2 else reversed(functions)):
                values[k], item[k] = measure(functions[k], pair, diff)
                print(label, i, k, item[k], flush=True)
            a, da, _ = values["native"]
            b, db, _ = values["specialized"]
            item["value"] = compare(a, b)
            if diff:
                item["tangent"] = compare(da, db)
            dest.append(item)
            snapshot(out, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--forward-only", action="store_true")
    args = parser.parse_args()
    run(args.out, forward_only=args.forward_only)
