"""Compare a complete late-time Kvaerno5 step with the ABCMB shared solver."""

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
from late import setup
from late_step import reduced_step


def run():
    pe, z, dz, t0, waves, switches, states, active = setup()
    t1 = t0 + 0.001
    solver = FixedIterKvaerno5(structure=pe.jac_structure, roll_chord=pe.roll_chord,
                               tails=pe.jac_tails, schur_tails=pe.schur_tails,
                               implicit_jvp="shared")
    term = diffrax.ODETerm(pe.get_derivatives)

    def make(small):
        def one(k, switch, y, bg, params):
            args = k, bg, params, switch
            if small:
                def field(t, x):
                    return pe.get_derivatives(t, x, args)
                return reduced_step(field, t0, t1, y, active, solver.conv_weight)
            out, error, dense, defect, _ = solver.step(
                term, t0, t1, y, args, jnp.zeros(()), False)
            out = eqx.error_if(out, defect != 0., "Invalid hierarchy structure")
            return out, error, dense["k"]

        modes = jax.vmap(one, in_axes=(0, 0, 0, None, None))
        batch = jax.vmap(modes, in_axes=(None, 0, 0, 0, 0))

        @eqx.filter_jit
        def evaluate(z, dz, k, cuts, y):
            def fn(bg, params):
                return batch(k, cuts, y, bg, params)
            return jvp_stage(fn, z, dz)
        return evaluate

    rows = dict(device=jax.devices()[0].device_kind, waves=len(waves), cosmologies=len(states),
                active=active.tolist(), log_a=float(t0), dt=float(t1-t0),
                inputs="fixed Gaussian test states", jax=jax.__version__)
    for small in (False, True):
        fn = make(small)
        inputs = jax.block_until_ready((z, dz, waves, switches, states))
        elapsed = []
        for i in range(11):
            start = time.perf_counter()
            result = jax.block_until_ready(fn(*inputs))
            elapsed.append(time.perf_counter() - start)
            if not i:
                print("First call", small, elapsed[0], flush=True)
        fields = ["state", "error", "stages", "state_jvp", "error_jvp", "stages_jvp"]
        arrays = dict(zip(fields, map(np.asarray, jax.tree.leaves(result)), strict=True))
        assert all(np.isfinite(a).all() for a in arrays.values())
        label = "seven" if small else "shared"
        rows[label] = dict(first_s=elapsed[0], warm_s=elapsed[1:], median_s=float(np.median(elapsed[1:])))
        if not small:
            reference = arrays
        else:
            rows["difference"] = {}
            for name, a in arrays.items():
                b = reference[name]
                scale = np.max(abs(b), axis=-1)
                delta = np.max(abs(a - b), axis=-1)
                rows["difference"][name] = dict(
                    max_abs=float(delta.max()), max_abs_control=float(scale.max()),
                    relative_l2=float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1.e-80)),
                    max_relative=float(np.max(delta / np.maximum(scale, 1.e-80))))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    values = run()
    args.output.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    print(values["difference"])
