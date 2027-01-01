"""Trace adaptive knots at the archived one-ULP reverse-path discrepancy.

Run in the pinned thermal CPU environment. Only the archived cosmological
inputs are needed. The comparison of saved samples uses matching time grids.
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils.batching import stack_batch
from atomic_rates import specialize
from boltzmann import physical, prepare
from hyrex import hydrogen

from . import mode_budget, saha, thermal_clock, thermal_dense, thermal_lu, thermal_rodas
from .thermal_neighbours import neighbourhood

NAMES = ("solve_emla_twophoton", "solve_emla", "solve_TLA")
MODES = ("hydrogen", "binary", "pi", "late")


def inputs():
    source = json.loads(Path(__file__).with_name("thermal-neighbours.json").read_text())
    a = np.array(source["original"], np.float64)
    b = np.array(source["reversed"], np.float64)
    if source["coordinate"] != "omega_b" or not np.array_equal(a[1:], b[1:]):
        raise ValueError("Unexpected archived inputs")
    if np.nextafter(a[0], -np.inf) != b[0]:
        raise ValueError("Expected a one-ULP reverse path")
    return neighbourhood(a, b, 0), source["stream_sha256"]


def experiment(rows, mode):
    if mode not in MODES or jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use a known mode and an FP64 CPU process")
    model = saha.activate(
        specialize(
            prepare(
                jnp.asarray(rows[:2]),
                grid="sparse",
                node_design=mode_budget.DESIGN,
                implicit_jvp="shared",
                indexed_saves=True,
                compact_history=True,
                row_major=True,
                external_ode=True,
            )
        )
    )
    rec = thermal_dense.parallel_output(model, chemistry=thermal_rodas.HydrogenRodas).RecModel

    def one(args):
        # Collect the three static method calls during tracing. There is no
        # side effect in the compiled adaptive time loop.
        stages = []

        def instrument(name):
            def solve(term, solver, *, saveat, **kwargs):
                if mode != "late" or name != NAMES[0]:
                    solver = thermal_rodas.ThermalRodas()
                control = kwargs["stepsize_controller"]
                if mode == "binary":
                    kwargs["stepsize_controller"] = thermal_clock.controller(control)
                elif mode == "pi":
                    kwargs["stepsize_controller"] = eqx.tree_at(
                        lambda c: (c.pcoeff, c.icoeff), control, (0.4, 0.3)
                    )
                result = dfx.diffeqsolve(term, solver, saveat=dfx.SaveAt(dense=True), **kwargs)
                out = thermal_dense.sample(result.interpolation, saveat.subs.ts)
                stages.append(
                    (
                        result.interpolation.ts,
                        result.stats["num_accepted_steps"],
                        result.stats["num_rejected_steps"],
                        out.ts,
                        out.ys,
                        kwargs["y0"],
                    )
                )
                return out

            return thermal_dense.bind(getattr(hydrogen.hydrogen_model, name), solve)

        class TracedHydrogen(saha.AtomicHydrogen):
            solve_emla_twophoton = instrument(NAMES[0])
            solve_emla = instrument(NAMES[1])
            solve_TLA = instrument(NAMES[2])

        early = rec.lna_axis_full[rec.idx_4He_equil]
        xe, t = thermal_dense._He(early, adjoint=rec.adjoint)(args)
        TracedHydrogen(
            xe, t, -jnp.log(1 + rec.z1), t.lastval, rec.twog_redshift, adjoint=rec.adjoint
        )(args, solver=thermal_lu.method())
        return t.lastval, xe.lastval, tuple(stages)

    @eqx.filter_jit
    def evaluate(x):
        params = stack_batch(
            [model.add_derived_parameters(physical(row)) for row in x], shard=False
        )[0]
        pre = model._get_BG_pre_recomb_vmapped(params)
        return eqx.filter_vmap(one)((pre.recomb_inputs, params))

    return jax.device_get(evaluate(jnp.asarray(rows)))


def describe(record):
    knots, accepted, rejected, times, y, y0 = record
    for array in record:
        np.testing.assert_array_equal(array[:2], array[2:4])
    counts = np.isfinite(times).sum(1)
    end = int(min(counts[:2]))
    if end < 1 or not np.isfinite(y[:2, :end]).all():
        raise ArithmeticError("Missing or invalid saved samples")
    shared = np.array_equal(times[0, :end], times[1, :end])
    info = dict(
        accepted=accepted.tolist(),
        rejected=rejected.tolist(),
        saved=counts.tolist(),
        initial_max_abs=float(np.max(abs(y0[0] - y0[1]))),
        first_time=times[:, 0].tolist(),
        last_knot=knots[np.arange(len(accepted)), accepted].tolist(),
        max_clock_difference=float(np.max(abs(times[1, :end] - times[0, :end]))),
        same_times=shared,
    )
    if shared:
        change = np.abs(y[0, :end] - y[1, :end]).reshape(end, -1)
        info["max_abs_by_field"] = np.max(change, axis=0).tolist()
        hit = np.flatnonzero(np.max(change, axis=1) > 1e-11)
        info["first_above_1e_minus_11"] = float(times[0, hit[0]]) if hit.size else None
    return info


def run(out, mode):
    rows, digest = inputs()
    t, x, stages = experiment(rows, mode)
    data = dict(
        mode=mode,
        stream_sha256=digest,
        versions={n: version(n) for n in ("jax", "diffrax", "hyrexy", "modax-solvers")},
        machine=platform.machine(),
        rows=rows.tolist(),
        helium_time_range=float(np.ptp(t)),
        helium_fraction_range=float(np.ptp(x)),
        phases={name: describe(p) for name, p in zip(NAMES, stages, strict=True)},
    )
    out.mkdir(exist_ok=True, parents=True)
    for name, stage in zip(NAMES, stages, strict=True):
        ts, na, nr, save_times, y, y0 = stage
        np.savez(out / f"{mode}-{name}.npz", ts=ts, na=na, nr=nr, t=save_times, y=y, y0=y0)
    (out / f"{mode}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("mode", choices=MODES)
    a = p.parse_args()
    run(a.directory, a.mode)
