"""Time direct Planck evaluations, with and without first derivatives, on shared inputs."""

import argparse
from copy import copy
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import host_background, stages
from common import fixture, measured, save, snapshot
from endpoint import Endpoint
from projection.angular import geometry
from projection.options import Projection
from projection.radial import radial_data
from research.planck.hmc.operator.device.options import Evolution
from score import make_force, pullback
from target import build_target


def candidates(original, evolution):
    """Share prepared ABCMB physics, retain the independently timed background stages."""
    with jax.default_device(jax.devices("cpu")[0]):
        from atomic_rates import specialize
        bg = copy(original)
        bg.model = specialize(original.model)
        background = stages(bg.model, map_recombination=True)[1][0]
        bg.background = host_background(background, original.gpu)
        bg.stages, bg.setup = {}, {}
    result = dict(native=original, chemistry=bg)
    ss = bg.model.SS
    table = radial_data(ss, "float32")
    angular = geometry(ss, fraction=.125, precision="float32")
    jax.block_until_ready((table, angular, original.angular, original.table))
    for support in ("full", "extended", "compact"):
        s = copy(bg)
        s.stages, s.setup = {}, {}
        s.projection = Projection("float32", .125, "float32", support)
        s.evolution = evolution
        s.table, s.angular = table, angular
        result[support] = s
    return result


def run(out, data, rate, evolution, widths, trials, derivatives, pipeline=False):
    if (out/"summary.json").exists():
        raise FileExistsError(out)
    spec = json.loads((Path(__file__).parents[2]/"nuisance.json").read_text())
    names, _, scale, score, _ = build_target(data, spec)
    force = make_force(score)
    x = fixture().reshape(-1, len(names))
    solver, base_s = measured(Endpoint, jnp.asarray(x[:2, :6]), rate)
    methods, extra_s = measured(candidates, solver, evolution)
    dev = solver.gpu
    report = dict(device=dev.device_kind, jax=jax.__version__, setup_s=base_s,
                  additional_s=extra_s, names=names, scale=scale.tolist(), rate=rate,
                  methods={name: dict(evolution=s.evolution.options(), atomic_rates=name != "native",
                                      projection=s.projection.options(), setup=s.setup)
                           for name, s in methods.items()}, passes={})
    snapshot(out, report)
    for diff in ([False, True] if derivatives else [False]):
        label = "dual" if diff else "primal"
        result = report["passes"][label] = {}
        for width in widths:
            # The full dual comparison uses one common width to constrain memory.
            if diff and width != 2:
                continue
            cases = list(methods) if width == 2 else ["native", "extended", "compact"]
            seq = result[width] = []
            for i in range(trials+1):
                values = x[(np.arange(width)+i*width) % len(x)]
                v = jax.device_put(values, dev)
                measured_one = dict(index=i, methods={})
                for name in (cases if i % 2 == 0 else reversed(cases)):
                    engine = methods[name]
                    rows = jax.block_until_ready(v[:, :6])
                    stamp = time.time()
                    start = time.perf_counter()
                    c, jac, counters, durations = engine.compute(rows, diff)
                    before = time.perf_counter()
                    if diff:
                        parts, gx, gc = force(v, c)
                        grad = pullback(gx, gc, jac)
                    else:
                        parts, grad = score(v, c), None
                    jax.block_until_ready((parts, grad))
                    end = time.perf_counter()
                    if parts.devices() != {dev} or (diff and grad.devices() != {dev}):
                        raise RuntimeError("Likelihood or gradient on the wrong device")
                    measurement = dict(unix=stamp, seconds=end-start, scoring_s=end-before,
                                       background_s=durations[0], evolution_s=durations[1],
                                       projection_s=durations[2], trials=counters.tolist(),
                                       evaluations_per_s=width/(end-start))
                    measured_one["methods"][name] = measurement
                    arrays = dict(x=v, c=c, parts=parts)
                    if diff:
                        arrays.update(grad=grad, jac=jac)
                    save(out, f"{name}_{label}_{width}_{i}", **arrays)
                    del arrays, c, jac, parts, grad
                seq.append(measured_one)
                report["cumulative_peak_MiB"] = dev.memory_stats()["peak_bytes_in_use"]/2**20
                snapshot(out, report)
                print(label, width, i, {k: round(a["seconds"], 5)
                                       for k, a in measured_one["methods"].items()}, flush=True)

    if pipeline:
        from pipeline import benchmark
        report["pipeline"] = benchmark(out, methods["extended"], x, score, trials)
        snapshot(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--rate", type=int, default=512)
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--widths", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--derivatives", action="store_true")
    p.add_argument("--pipeline", action="store_true",
                   help="Overlap CPU and CUDA across groups within the same four positions")
    Evolution.arguments(p)
    args = p.parse_args()
    if args.trials < 1 or not all(0 < n <= 10 for n in args.widths):
        p.error("Use one or more warm trials with widths between 1 and 10")
    if args.derivatives and 2 not in args.widths:
        p.error("The derivative pass requires a width of two")
    if args.pipeline and not {1, 2, 4}.issubset(args.widths):
        p.error("Use widths 1, 2 and 4 to measure the pipeline")
    run(args.out, args.data, args.rate, Evolution.parse(args, p),
        args.widths, args.trials, args.derivatives, args.pipeline)
