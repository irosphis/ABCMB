"""Isolate integration choices using one background and one projector per input pair."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from common import fixture, measured, save, snapshot
from difference import STEPS
from endpoint import Endpoint
from projection.radial import projector
from research.planck.hmc.operator.device.binding import make_call
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.options import Evolution
from research.planck.hmc.operator.device.stages import interfaces

METHODS = {
    "baseline": Evolution(),
    "ordered": Evolution(descending=True),
    "events": Evolution(align_events=True, descending=True),
    "events_local": Evolution(align_events=True, descending=True, register_factors=True),
    "rodas": Evolution("rodas5p", descending=True),
    "combined": Evolution("rodas5p", align_events=True, descending=True),
    "combined_local": Evolution("rodas5p", align_events=True, descending=True, register_factors=True),
    "combined_phase": Evolution("rodas5p", align_events=True, descending=True,
                                register_factors=True, phase_limit=True),
    "combined_mixed": Evolution("rodas5p", align_events=True, descending=True,
                                register_factors=True, pcr_precision="mixed"),
    "combined_fp32": Evolution("rodas5p", align_events=True, descending=True,
                               register_factors=True, pcr_precision="fp32"),
}


def refined_methods():
    methods = {k: METHODS[k] for k in ("baseline", "events", "combined", "combined_phase",
                                       "events_local", "combined_local")}
    for level in (1, 2):
        for method in ("kvaerno5", "rodas5p"):
            methods[f"{method}_x{1 << level}"] = Evolution(
                method, align_events=True, descending=True, register_factors=True, refinement=level)
    return methods


def integrate(out, rate, differences, meter=False, independent=None, refine=False):
    methods = refined_methods() if refine else METHODS
    if (out/"summary.json").exists():
        raise FileExistsError(out)
    points = fixture()
    rows = jnp.asarray(points[0, :, :6])
    solver, setup = measured(Endpoint, rows, rate)
    dev = solver.gpu
    model = solver.model
    pe = model.PE
    grid = Grid(rate)
    encode, decode = interfaces(pe, grid)
    variants = tuple(methods)
    report = dict(
        device=dev.device_kind, jax=jax.__version__, setup_s=setup,
        methods={k: v.options() for k, v in methods.items()},
        times=solver.samples, modes=len(pe.k_axis_perturbations), rate=rate, passes={})
    snapshot(out, report)
    for diff in (False, True):
        label = "dual" if diff else "primal"
        project, binding = measured(projector, model.SS, diff)
        kernels = {}
        current = dict(radial_binding_s=binding, bindings={}, batches=[])
        report["passes"][label] = current
        for key, method in methods.items():
            def build():
                return jax.jit(make_call(pe, grid, 4 if diff else 0, warp=True, evolution=method))
            kernels[key], current["bindings"][key] = measured(build)

        def evaluate(x, tag, keys):
            (z, dz, dp), background_s = measured(solver.background, jnp.asarray(x[:, :6]), diff)
            args, encode_s = measured(encode, z, dz)
            timing = dict(name=tag, background_s=background_s, encode_s=encode_s, methods={})
            control = None
            paired = {}
            for key in keys:
                (history, status), elapsed = measured(kernels[key], *args, pe.k_axis_perturbations)
                stats = np.asarray(status)
                fail = (stats[..., 0] != 0) | (stats[..., 3] != solver.samples)
                if fail.any():
                    raise ArithmeticError((key, tag, np.argwhere(fail)[:5], stats[fail][:5]))
                if key in ("ordered", "baseline"):
                    if control is not None:
                        if not bool(jnp.array_equal(history, control[0])):
                            raise ArithmeticError("Reordering changed a physical history")
                        np.testing.assert_array_equal(stats, control[1])
                    control = history, stats
                    if key == "ordered":
                        timing["methods"][key] = dict(kernel_s=elapsed)
                        continue
                pair = key.removesuffix("_local")
                if pair in ("events", "combined") and not tag.startswith("fd_"):
                    if pair in paired:
                        previous, prev_status = paired.pop(pair)
                        timing.setdefault("local", {})[pair] = dict(
                            equal_history=bool(jnp.array_equal(previous, history)),
                            max_history_shift=float(jnp.max(jnp.abs(previous-history))),
                            changed_modes=int(np.any(prev_status != stats, axis=-1).sum()))
                    else:
                        paired[pair] = history, stats
                if meter and tag == f"{label}_{len(points)-1}" and key in ("combined", "combined_local"):
                    from meter import study
                    info = current.setdefault("meter", {})
                    try:
                        info[key], counts = study(pe, grid, METHODS[key], args,
                                                  pe.k_axis_perturbations, stats, history)
                        save(out, f"cycles_{key}_{label}", counts=counts, waves=pe.k_axis_perturbations)
                        print(label, key, info[key]["relative_cost"], flush=True)
                    except Exception as error:
                        # Profiling uses optional CuPy and is separate from the XLA evaluations.
                        info[key] = dict(failure=type(error).__name__, message=str(error)[:240])
                        print(label, key, info[key], flush=True)
                (pt, dpt), decode_s = measured(decode, history, args[-1], z, dz)
                (c, jac), projection_s = measured(project, solver.table, z, dz, dp, pt, dpt,
                                                  solver.angular)
                if c.devices() != {dev} or (diff and jac.devices() != {dev}):
                    raise RuntimeError("Unexpected spectrum device")
                values = dict(x=x, c=c, status=stats)
                if diff:
                    values.update(jac=jac)
                save(out, f"{key}_{tag}", **values)
                timing["methods"][key] = dict(kernel_s=elapsed, decode_s=decode_s,
                                               projection_s=projection_s,
                                               trials=int(stats[..., 1].sum()),
                                               rejects=int(stats[..., 2].sum()),
                                               max_trials=int(stats[..., 1].max()))
            current["batches"].append(timing)
            report["peak_MiB"] = dev.memory_stats()["peak_bytes_in_use"]/2**20
            snapshot(out, report)
            print(tag, {k: round(v["kernel_s"], 5) for k, v in timing["methods"].items()},
                  flush=True)

        for i, x in enumerate(points):
            evaluate(x, f"{label}_{i}", variants if i in (0, 1, 4) else variants[::-1])
        if differences and not diff:
            config = json.loads((Path(__file__).parents[1]/"stage/points.json").read_text())
            scale = np.asarray(config["scale"])
            for i in range(6):
                for j, step in enumerate(STEPS):
                    x = np.repeat(points[0, :1], 2, axis=0)
                    x[:, i] += np.array([1., -1.])*step*scale[i]
                    evaluate(x, f"fd_{i}_{j}", ("baseline", "events", "combined", "combined_phase"))

    if independent:
        from independent import compare
        if independent.exists():
            raise FileExistsError(independent)
        independent.mkdir(parents=True)
        with np.load(out/"combined_local_primal_0.npz") as f:
            compare(independent, solver, grid, points[0], f["c"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--rate", type=int, default=512)
    p.add_argument("--differences", action="store_true")
    p.add_argument("--independent", type=Path,
                   help="Separate output directory for forward-only trajectory layout controls")
    p.add_argument("--meter", action="store_true",
                   help="Use separate clock64-instrumented Rodas5P replicas after warm-up")
    p.add_argument("--refine", action="store_true",
                   help="Compare aligned methods with two tighter integration grids")
    opts = p.parse_args()
    integrate(opts.out, opts.rate, opts.differences, opts.meter, opts.independent, opts.refine)
