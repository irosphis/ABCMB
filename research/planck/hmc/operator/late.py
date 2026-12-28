"""Assemble one late-time implicit system from eight physical RHS evaluations."""

import argparse
import json
from pathlib import Path
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.batching import jvp_stage
from abcmb.utils.fixediter_kvaerno5 import hierarchy_apply, hierarchy_factor
from active import active_rows, solve_from_rhs
from boltzmann import prepare, stages

HMC = Path(__file__).resolve().parents[1]


def setup():
    x = jnp.asarray(json.loads((HMC / "stage/points.json").read_text())["seed_x"])[:, :6]
    m = prepare(x, grid="sparse", indexed_saves=True, implicit_jvp="shared",
                compact_history=True, row_major=True)
    pe = m.PE
    _, (background, _, _) = stages(m)
    z, dz, _ = jax.block_until_ready(background(x, True))
    print("Background ready", flush=True)
    n = 1 + sum(s.num_equations for s in pe.species_list)
    k = pe.k_axis_perturbations
    active = active_rows(pe, 7)
    assert len(active) == 7 and n == 103
    t = jnp.asarray(-0.1)

    def detect(bg, params):
        rsa = jax.vmap(lambda q: pe.get_rsa_switch(q, (bg, params)))(k)
        fluid = max(pe.specs["ufa_ktau_trigger"], pe.specs["3efa_ktau_trigger"])
        return rsa, (rsa < t) & (k * bg.tau(t) > fluid)

    switches, mask = jax.jit(jax.vmap(detect))(*z)
    take = np.flatnonzero(np.asarray(mask).all(axis=0))
    assert len(take)
    waves, cuts = k[take], switches[:, take]
    rhs = jnp.asarray(np.random.default_rng(381).normal(size=(2, len(take), n)))

    return pe, z, dz, t, waves, cuts, rhs, active


def run():
    pe, z, dz, t, waves, cuts, rhs, active = setup()
    n = rhs.shape[-1]
    scale = 0.26 * 0.001

    def method(kind):
        def one(q, switch, b, bg, params):
            def field(y):
                return pe.get_derivatives(t, y, (q, bg, params, switch))

            if kind == "seven":
                return solve_from_rhs(field, scale, b, active)
            a = jax.jacfwd(field)(jnp.zeros_like(b))
            matrix = jnp.eye(n, dtype=b.dtype) - scale * a
            if kind == "dense":
                return jnp.linalg.solve(matrix, b)
            factors = hierarchy_factor(matrix, pe.schur_tails, cyclic=True)
            return hierarchy_apply(factors, b, pe.schur_tails)

        modes = jax.vmap(one, in_axes=(0, 0, 0, None, None))
        batch = jax.vmap(modes, in_axes=(None, 0, 0, 0, 0))

        @eqx.filter_jit
        def evaluate(z, dz, k, cuts, rhs):
            def fn(bg, params):
                return batch(k, cuts, rhs, bg, params)
            return jvp_stage(fn, z, dz)
        return evaluate

    out = dict(log_a=float(t), gamma_dt=scale, states=n, active=active.tolist(),
               waves=len(waves), cosmologies=len(rhs), device=jax.devices()[0].device_kind,
               jax=jax.__version__, wave_range=[float(waves[0]), float(waves[-1])], runs={})
    for diff in (False, True):
        for name in (("dense", "seven") if diff else ("dense", "cyclic", "seven")):
            fn = method(name)
            inputs = jax.block_until_ready((z, dz if diff else None, waves, cuts, rhs))
            samples = []
            for _ in range(11):
                start = time.perf_counter()
                result = jax.block_until_ready(fn(*inputs))
                samples.append(time.perf_counter() - start)
            values = [np.asarray(a) for a in jax.tree.leaves(result)]
            assert all(np.all(np.isfinite(a)) for a in values)
            if name == "dense":
                reference = values
            errors = []
            for a, b in zip(values, reference):
                num = np.max(abs(a - b), axis=-1)
                den = np.max(abs(b), axis=-1)
                errors.append(float(np.max(num / np.maximum(den, 1.e-80))))
            label = name + ("_jvp" if diff else "")
            out["runs"][label] = dict(first_s=samples[0], warm_s=samples[1:],
                                      median_s=float(np.median(samples[1:])),
                                      max_relative=errors)
            print(label, errors, out["runs"][label]["median_s"], flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
