"""Separate row vectorization and dense saves for a four-direction force on CPU."""

import argparse
from itertools import permutations
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from boltzmann import stages
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from .saha import activate
from .thermal_dense import parallel_output
from .thermal_device_replay import model_at, timed, write
from .thermal_lu import inline_lu
from .thermal_lu_replay import compare_pair
from .thermal_value_replay import rows


def program(model, vector):
    f = stages(
        model,
        map_recombination=True,
        late_tau=True,
        integral_order=4,
        external_ode=True,
        parallel_phases=vector,
    )[1][0]
    return jax.jit(lambda pair: f(pair, True))


def compile_one(f, pair):
    t = time.perf_counter()
    obj = f.lower(pair).compile()
    first = time.perf_counter() - t
    out = obj.memory_analysis()
    lines = obj.as_text() or ""
    return obj, dict(
        compile_s=first,
        temporary_bytes=out.temp_size_in_bytes,
        output_bytes=out.output_size_in_bytes,
        while_ops=lines.count(" while("),
        dynamic_updates=lines.count(" dynamic-update-slice("),
        selects=lines.count(" select("),
    )


def run(path, target):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use a CPU process with FP64 enabled")
    population, source = rows(path)
    ids = np.r_[0, np.linspace(1, len(population) - 1, 12, dtype=int)]
    inputs = jnp.asarray(population[ids])
    model = activate(model_at(inputs[0]))
    inline = inline_lu(model)
    trials = (program(inline, False), program(inline, True), program(parallel_output(model), True))
    report = dict(
        programs=["mapped", "vector", "vector_hermite"],
        jax=jax.__version__,
        input_indices=ids.tolist(),
        stream_sha256=source,
        compiler=[],
        errors=[{}, {}],
        times=[],
    )
    encode, _ = interfaces(model.PE, Grid())
    jobs = []
    for i, f in enumerate(trials):
        obj, meta = compile_one(f, inputs[0])
        _, meta["warmup_s"] = timed(obj, inputs[0])
        jobs.append(obj)
        report["compiler"].append(meta)
        print(report["programs"][i], meta, flush=True)
        write(target, report)
    orders = tuple(permutations(range(3)))
    for i, x in enumerate(inputs[1:]):
        result = [None] * 3
        times = [None] * 3
        for j in orders[i % len(orders)]:
            result[j], times[j] = timed(jobs[j], x)
        for j in (1, 2):
            compare_pair(report["errors"][j - 1], encode, result[0], result[j])
        report["times"].append(times)
        write(target, report)
    t = np.asarray(report["times"])
    report.update(
        median_s=np.median(t, axis=0).tolist(),
        ratio_to_mapped=np.median(t[:, 0:1] / t, axis=0).tolist(),
        wins_vs_mapped=(t < t[:, 0:1]).sum(axis=0).tolist(),
    )
    write(target, report)
    print("Finished", report["median_s"], report["ratio_to_mapped"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.input, args.output)
