"""Check the four-channel stage against ABCMB Jacobians on all four switch regimes."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import prepare, stages
from feedback import apply, assemble, layout, solve

HMC = Path(__file__).resolve().parents[1]


def run():
    x = jnp.asarray(json.loads((HMC / "stage/points.json").read_text())["seed_x"])[:, :6]
    model = prepare(x, grid="sparse", indexed_saves=True, implicit_jvp="shared",
                    compact_history=True, row_major=True)
    pe = model.PE
    k = pe.k_axis_perturbations
    n = 1 + sum(s.num_equations for s in pe.species_list)
    assert n == 103
    _, (background, _, _) = stages(model)
    (bg, params), _, _ = jax.block_until_ready(background(x, False))
    cuts = jax.jit(jax.vmap(jax.vmap(
        lambda q, b, p: pe.get_rsa_switch(q, (b, p)), in_axes=(0, None, None)),
        in_axes=(None, 0, 0)))(k, bg, params)
    indices = layout(pe)
    print("Background ready", flush=True)

    def one(t, q, rsa, b, p, rhs, scale):
        field = lambda y: pe.get_derivatives(t, y, (q, b, p, rsa))
        jac = jax.jacfwd(field)(jnp.zeros(n))
        kt = q * b.tau(t)
        flags = (kt > pe.specs["ufa_ktau_trigger"]).astype(int)
        flags += 2 * (kt > pe.specs["3efa_ktau_trigger"]) + 4 * (t > rsa)
        factors = assemble(pe, t, q, rsa, b, p)
        probe = apply(factors, jnp.eye(n), indices)
        rhs = rhs.at[:, 0].set(field(rhs[:, 0]))
        return flags, jac, probe, rhs, solve(factors, scale, rhs, indices)

    group = jax.vmap(one, in_axes=(None, 0, 0, None, None, 0, None))
    all_modes = jax.jit(jax.vmap(group, in_axes=(None, None, 0, 0, 0, 0, None)))
    rng = np.random.default_rng(2031)
    times = [-11., -9., -8., -7.2, -7., -6.8, -6., -5., -4., -2., -0.1]
    results = {}
    for step in [0.001, 0.01, 0.0001]:
        stats = {}
        scale = 0.26 * step
        for t in times:
            raw = jnp.asarray(rng.normal(size=(2, len(k), n, 4)))
            flags, jac, probe, rhs, trial = jax.device_get(all_modes(t, k, cuts, bg, params, raw, scale))
            assert all(np.isfinite(a).all() for a in (jac, probe, rhs, trial))
            for code in np.unique(flags):
                mask = flags == code
                a = jac[mask]
                mat = np.eye(n) - scale*a
                b, candidate = rhs[mask], trial[mask]
                ref = np.linalg.solve(mat, b)
                norm = lambda v: np.max(abs(v), axis=1)
                residual = norm(mat @ candidate - b)
                denom = np.max(abs(mat).sum(-1), axis=1)[:, None] * norm(candidate) + norm(b)
                metrics = dict(entry_error=abs(probe[mask] - a)/(1 + abs(a)),
                               solution_error=norm(candidate - ref) / norm(ref),
                               backward_error=residual / denom)
                row = stats.setdefault(str(code), dict(matrices=0))
                row["matrices"] += len(a)
                for name, err in metrics.items():
                    key = "max_" + name
                    if key not in row or row[key] < np.max(err):
                        row[key] = float(np.max(err))
                        row[key + "_log_a"] = t
        if set(stats) != {"0", "1", "3", "7"}:
            raise ValueError("Expected all four physical switch configurations")
        for row in stats.values():
            if (row["max_entry_error"] > 1e-9 or row["max_solution_error"] > 1e-8
                    or row["max_backward_error"] > 1e-10):
                raise ArithmeticError(f"Four-channel stage regression at step {step}: {row}")
        results[str(step)] = stats
        print(step, stats, flush=True)
    return dict(times=times, gamma=0.26, k_count=int(len(k)), cosmologies=len(x), by_step=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    opts.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
