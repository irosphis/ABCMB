"""Compare assembly and application for a batch of physical implicit stage matrices."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.fixediter_kvaerno5 import banded_factor, hierarchy_apply, hierarchy_factor
from boltzmann import prepare, stages
from feedback import assemble, layout, solve

HMC = Path(__file__).resolve().parents[1]


def run(out):
    x = jnp.asarray(json.loads((HMC / "stage/points.json").read_text())["seed_x"])[:, :6]
    model = prepare(x, grid="sparse", indexed_saves=True, implicit_jvp="colored",
                    compact_history=True, row_major=True)
    pe = model.PE
    k = pe.k_axis_perturbations
    _, (background, _, _) = stages(model)
    (bg, params), _, _ = jax.block_until_ready(background(x, False))
    cuts = jax.jit(jax.vmap(jax.vmap(
        lambda q, b, p: pe.get_rsa_switch(q, (b, p)), in_axes=(0, None, None)),
        in_axes=(None, 0, 0)))(k, bg, params)
    indices = layout(pe)
    n = 103
    scale = 0.26 * 0.001
    print("Background ready", flush=True)
    times = [-11., -8., -7., -6., -0.1]
    rhs = jnp.asarray(np.random.default_rng(901).normal(size=(len(x), len(k), n, 5)))
    inputs = jax.block_until_ready((jnp.asarray(times), k, cuts, bg, params, rhs))
    report = dict(device=jax.devices()[0].device_kind, jax=jax.__version__, times=times,
                  modes=len(k), cosmologies=len(x), rhs_columns=5, gamma_dt=scale, runs={})
    out.mkdir(parents=True, exist_ok=True)

    def method(kind):
        def one(t, q, switch, b, p, vectors):
            def field(y):
                return pe.get_derivatives(t, y, (q, b, p, switch))
            if kind == "four":
                a = assemble(pe, t, q, switch, b, p)
                return solve(a, scale, vectors, indices, parallel=True), jnp.zeros(())
            if kind == "colored":
                factors, defect = banded_factor(field, jnp.zeros(n), scale, pe.schur_tails,
                                                True, checked_cyclic=True)
            else:
                mat = jnp.eye(n) - scale * jax.jacfwd(field)(jnp.zeros(n))
                if kind == "dense":
                    return jnp.linalg.solve(mat, vectors), jnp.zeros(())
                factors = hierarchy_factor(mat, pe.schur_tails, cyclic=True)
                defect = jnp.zeros(())
            solutions = jax.vmap(lambda v: hierarchy_apply(factors, v, pe.schur_tails),
                                  in_axes=1, out_axes=1)(vectors)
            return solutions, defect

        nodes = jax.vmap(one, in_axes=(0, None, None, None, None, None))
        waves = jax.vmap(nodes, in_axes=(None, 0, 0, None, None, 0))
        return jax.jit(jax.vmap(waves, in_axes=(None, None, 0, 0, 0, 0)))

    # The same five time slices and the same RHS are used in every call.
    # Random columns probe the inverse. These are not trajectory states or JVPs.
    funcs = {name: method(name) for name in ("dense", "shared", "colored", "four")}
    for i in range(13):
        for name in (list(funcs) if i % 2 == 0 else list(reversed(funcs))):
            start = time.perf_counter()
            values, defect = jax.block_until_ready(funcs[name](*inputs))
            elapsed = time.perf_counter() - start
            if i == 0:
                val = np.asarray(values)
                assert np.isfinite(val).all() and float(jnp.max(defect)) < 1e-10
                if name == "dense":
                    reference = val
                error = np.max(abs(val-reference), axis=-2) / np.max(abs(reference), axis=-2)
                row = dict(first_s=elapsed, max_relative_by_time=np.max(error, axis=(0, 1, 3)).tolist(),
                           warm_s=[])
                report["runs"][name] = row
                print(name, row, flush=True)
            else:
                row = report["runs"][name]
                row["warm_s"].append(elapsed)
                row["median_s"] = float(np.median(row["warm_s"]))
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if jax.default_backend() == "gpu":
        report["peak_MiB"] = jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2**20
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({k: v["median_s"] for k, v in report["runs"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
