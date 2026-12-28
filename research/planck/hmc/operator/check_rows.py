"""Compare full and reduced implicit stages on ABCMB Jacobians from two Planck seeds."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from active import active_rows, reduced_solve
from boltzmann import prepare, stages

HMC = Path(__file__).resolve().parents[1]


def run():
    fixture = json.loads((HMC / "stage/points.json").read_text())
    x = jnp.asarray(fixture["seed_x"])[:, :6]
    m = prepare(x, grid="sparse", indexed_saves=True, implicit_jvp="shared",
                compact_history=True, row_major=True)
    pe = m.PE
    k = pe.k_axis_perturbations
    n = 1 + sum(s.num_equations for s in pe.species_list)
    assert n == 103
    _, (background, _, _) = stages(m)
    (bg, params), _, _ = jax.block_until_ready(background(x, False))
    cuts = jax.jit(jax.vmap(jax.vmap(
        lambda q, b, p: pe.get_rsa_switch(q, (b, p)), in_axes=(0, None, None)),
        in_axes=(None, 0, 0)))(k, bg, params)

    def one(t, q, rsa, b, p):
        def vf(y):
            return pe.get_derivatives(t, y, (q, b, p, rsa))
        jac = jax.jacfwd(vf)(jnp.zeros(n))
        kt = q * b.tau(t)
        flags = (kt > pe.specs["ufa_ktau_trigger"]).astype(int)
        flags += 2 * (kt > pe.specs["3efa_ktau_trigger"]) + 4 * (t > rsa)
        return flags, jac

    group = jax.vmap(one, in_axes=(None, 0, 0, None, None))
    all_modes = jax.jit(jax.vmap(group, in_axes=(None, None, 0, 0, 0)))
    rng = np.random.default_rng(2031)
    results = {}
    times = [-11., -9., -8., -7.2, -7., -6.8, -6., -5., -4., -2., -0.1]
    # A fixed diagnostic step length decouples the algebra check from
    # adaptive integration. One RHS is a physical slope at a random state.
    gdt = 0.26 * 0.001
    for t in times:
        flags, jac = jax.device_get(all_modes(t, k, cuts, bg, params))
        assert np.isfinite(jac).all()
        for code in np.unique(flags):
            a = jac[flags == code]
            active = active_rows(pe, int(code))
            frozen = np.setdiff1d(np.arange(n), active)
            assert not np.any(a[:, frozen, :]), (code, t)
            count = len(a)
            row = results.setdefault(str(code), dict(rows=len(active), matrices=0, max_nonzero=0,
                                     max_solution_error=0., max_backward_error=0., max_omission_error=0.))
            row["matrices"] += count
            row["max_nonzero"] = max(row["max_nonzero"], int(np.count_nonzero(a, axis=(1, 2)).max()))
            mat = np.eye(n) - gdt * a
            rhs = rng.normal(size=(count, n, 4))
            rhs[..., :1] = a @ rhs[..., :1]
            full = np.linalg.solve(mat, rhs)
            core = mat[:, active[:, None], active]
            coupling = mat[:, active[:, None], frozen]
            reduced = rhs.copy()
            reduced[:, active] = np.linalg.solve(core, rhs[:, active] - coupling @ rhs[:, frozen])
            wrong = rhs.copy()
            wrong[:, active] = np.linalg.solve(core, rhs[:, active])
            assert np.isfinite(reduced).all()
            norm = lambda x: np.max(abs(x), axis=1)
            scale = np.maximum(norm(full), 1.e-80)
            resid = norm(mat @ reduced - rhs)
            denom = np.max(abs(mat).sum(-1), axis=1)[:, None] * norm(reduced) + norm(rhs)
            for key, err in [("max_solution_error", norm(full - reduced) / scale),
                             ("max_omission_error", norm(full - wrong) / scale),
                             ("max_backward_error", resid / denom)]:
                row[key] = max(row[key], float(np.max(err)))
            if "jax_solution_error" not in row:
                test = reduced_solve(jnp.asarray(mat[:1]), jnp.asarray(rhs[:1]), active)
                err = norm(full[:1] - np.asarray(test)) / scale[:1]
                row["jax_solution_error"] = float(err.max())
    return dict(times=times, gamma_dt=gdt, k_count=int(len(k)), cosmologies=len(x), by_code=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    result = run()
    opts.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
