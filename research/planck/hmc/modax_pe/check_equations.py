"""Verify all 103 by 103 coefficients against ABCMB in the solver environment."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from modax_pe.hierarchy import DLOGF, KEEP, PATTERN, N, rhs


def check(pe, bg, params, start, cut):
    from abcmb.species import MassiveNeutrino
    from research.planck.hmc.operator.device.coefficients import background_fields
    from research.planck.hmc.operator.device.source import validate

    validate(pe)
    np.testing.assert_array_equal(MassiveNeutrino.dlfdlq_3p, DLOGF)
    cols, _ = pe._table_layout()
    np.testing.assert_array_equal(cols, KEEP)
    ks = pe.k_axis_perturbations

    def at(t, k, c, b, p):
        jac = jax.jacfwd(lambda y: pe.get_derivatives(t, y, (k, b, p, c)))(jnp.zeros(N))
        return jac, background_fields(pe, t, b, p)

    rows = jax.jit(jax.vmap(jax.vmap(at, (0, 0, 0, None, None)), (0, None, 0, 0, 0)))
    rng = np.random.default_rng(617)
    times = [
        np.full(start.shape, t) for t in (-10.0, -8.0, -7.113, -7.0, -6.4, -5.0, -2.0, -0.113, 0.0)
    ]
    times.extend(rng.uniform(start, 0.0) for _ in range(6))
    basis = np.eye(N)
    report = {}
    modes = np.asarray(ks)
    cut = np.asarray(cut)
    for time in times:
        target, fields = jax.device_get(rows(time, ks, cut, bg, params))
        for b, i in np.ndindex(time.shape):
            k, t = modes[i], time[b, i]
            u = fields[b, i]
            phase = int(k * u[0] > 30.0) + int(k * u[0] > 31.0) + int(t > cut[b, i])
            ref = target[b, i]
            for active in (-1, phase):
                data = rhs(basis, t, (k, active, cut[b, i]), u)
                found = np.stack(np.broadcast_arrays(*data))
                err = np.abs(found - ref) / (1.0 + np.abs(ref))
                if (
                    not np.isfinite(err).all()
                    or err.max() > 1.0e-9
                    or np.any(found[~PATTERN])
                    or np.any(ref[~PATTERN])
                ):
                    loc = np.unravel_index(err.argmax(), err.shape)
                    raise ArithmeticError(
                        (k, t, phase, active, loc, found[loc], ref[loc], np.max(abs(ref[~PATTERN])))
                    )
                item = report.setdefault(str(phase), {"count": 0, "max_scaled": 0.0})
                item["count"] += 1
                item["max_scaled"] = max(float(err.max()), item["max_scaled"])
    if sorted(report) != ["0", "1", "2", "3"]:
        raise ValueError("Check all regimes")
    return {"comparisons": report, "pattern_entries": int(PATTERN.sum())}


if __name__ == "__main__":
    from research.planck.hmc.operator.trajectory import HERE, initial

    from boltzmann import prepare, stages

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    opt = parser.parse_args()
    x = jnp.asarray(json.loads((HERE.parent / "stage/points.json").read_text())["seed_x"])[:, :6]
    model = prepare(
        x,
        grid="sparse",
        indexed_saves=True,
        implicit_jvp="shared",
        compact_history=True,
        row_major=True,
    )
    _, (background, _, _) = stages(model)
    (bg, params), _, _ = background(x, False)
    pe = model.PE
    start, cut, _ = initial(pe, bg, params, pe.k_axis_perturbations)
    out = check(pe, bg, params, start, cut)
    opt.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
