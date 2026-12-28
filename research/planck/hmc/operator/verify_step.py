"""Check one full implicit step on physical coefficients with four cosmological directions."""

import argparse
import json
from pathlib import Path
import time

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.batching import jvp_stage
from abcmb.utils.fixediter_kvaerno5 import FixedIterKvaerno5
from boltzmann import prepare, stages
from research.planck.hmc.operator.feedback_step import grouped_step, step

HMC = Path(__file__).resolve().parents[1]


def run(path, grouped):
    x = jnp.asarray(json.loads((HMC / "stage/points.json").read_text())["seed_x"])[:, :6]
    model = prepare(x, grid="sparse", indexed_saves=True, implicit_jvp="shared",
                    compact_history=True, row_major=True)
    pe = model.PE
    k = pe.k_axis_perturbations
    _, (background, _, _) = stages(model)
    z, dz, _ = jax.block_until_ready(background(x, True))
    cuts = jax.jit(jax.vmap(jax.vmap(
        lambda q, b, p: pe.get_rsa_switch(q, (b, p)), in_axes=(0, None, None)),
        in_axes=(None, 0, 0)))(k, *z)
    print("Background ready", flush=True)
    solver = FixedIterKvaerno5(structure=pe.jac_structure, roll_chord=pe.roll_chord,
                              tails=pe.jac_tails, schur_tails=pe.schur_tails,
                              implicit_jvp="shared")
    term = diffrax.ODETerm(pe.get_derivatives)

    def make(kind):
        def one(t, q, switch, y, bg, params):
            args = q, bg, params, switch
            if kind == "grouped":
                return grouped_step(pe, t, t+0.001, y, args, solver.conv_weight)
            if kind == "four":
                return step(pe, t, t+0.001, y, args, solver.conv_weight)
            out, error, dense, defect, _ = solver.step(
                term, t, t+0.001, y, args, jnp.zeros(()), False)
            out = eqx.error_if(out, defect != 0., "Invalid hierarchy structure")
            return out, error, dense["k"]

        wave = jax.vmap(one, in_axes=(None, 0, 0, 0, None, None))
        batch = jax.vmap(wave, in_axes=(None, None, 0, 0, 0, 0))

        @eqx.filter_jit
        def evaluate(t, k, cut, y, z, dz):
            def physical(bg, params):
                return batch(t, k, cut, y, bg, params)
            return jvp_stage(physical, z, dz)
        return evaluate

    methods = {kind: make(kind) for kind in ("shared", "grouped" if grouped else "four")}
    states = jnp.asarray(np.random.default_rng(724).normal(size=(2, len(k), 103)))
    report = dict(device=jax.devices()[0].device_kind, jax=jax.__version__, waves=len(k),
                  cosmologies=len(x), dt=0.001, states="fixed Gaussian vectors", rows=[])
    labels = ["state", "error", "slopes", "state_jvp", "error_jvp", "slopes_jvp"]
    for t in (-9., -7., -6., -0.1):
        inputs = jax.block_until_ready((jnp.asarray(t), k, cuts, states, z, dz))
        row = dict(log_a=t)
        for name, fn in methods.items():
            elapsed = []
            for i in range(5):
                start = time.perf_counter()
                values = jax.block_until_ready(fn(*inputs))
                elapsed.append(time.perf_counter()-start)
            arrays = dict(zip(labels, map(np.asarray, jax.tree.leaves(values)), strict=True))
            assert all(np.isfinite(a).all() for a in arrays.values())
            row[name] = dict(first_s=elapsed[0], warm_s=elapsed[1:], median_s=float(np.median(elapsed[1:])))
            print(t, name, elapsed[0], row[name]["median_s"], flush=True)
            if name == "shared":
                control = arrays
                continue
            diff = {}
            for key, a in arrays.items():
                b = control[key]
                scale, delta = np.max(abs(b), axis=-1), np.max(abs(a-b), axis=-1)
                diff[key] = dict(relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1.e-80)),
                                 max_abs=float(delta.max()), max_abs_control=float(scale.max()),
                                 max_relative=float(np.max(delta / np.maximum(scale, 1.e-80))))
            row["difference"] = diff
        report["rows"].append(row)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grouped", action="store_true")
    args = parser.parse_args()
    run(args.output, args.grouped)
