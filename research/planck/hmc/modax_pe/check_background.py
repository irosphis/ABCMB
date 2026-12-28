"""Check a physical shared clock through HyRex and the 200-mode ABCMB encoder.

Run under MODAX_TARGET=cpu and JAX_PLATFORMS=cpu. A separate CPU control
also holds the clock fixed and reassembles the original post-recombination
background to isolate any changes introduced by the stage adapter.
"""

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from boltzmann import prepare, stages

from .background import encode
from .clock import quadrature
from .clock_reference import compare
from .measure import FIELDS, inputs, measured
from .shared_clock import all_columns, post


def differences(a, b):
    reference, alternative = np.asarray(a), np.asarray(b)
    if (
        reference.shape != alternative.shape
        or not np.isfinite(reference).all()
        or not np.isfinite(alternative).all()
    ):
        raise ArithmeticError("Shape mismatch or invalid output")
    axes = tuple(range(1, reference.ndim))
    s = np.sqrt(np.sum(reference**2, axis=axes))
    err = alternative - reference
    return {
        "max_scaled": np.max(abs(err) / (1.0 + abs(reference)), axis=axes).tolist(),
        "rms": np.sqrt(np.mean(err**2, axis=axes)).tolist(),
        "l2_ratio": np.where(
            s > 0.0, np.sqrt(np.sum(err**2, axis=axes)) / np.where(s > 0.0, s, 1.0), None
        ).tolist(),
    }


def evaluate(m, z, dz, folder):
    coefficients = encode(m.PE, z, dz)
    (table, steps), elapsed = measured(jax.jit(all_columns), coefficients)
    if steps.shape != (2,) or table.shape != (5, 2, 10000):
        raise ValueError("The clock must have one row per cosmology")
    val, dot = jax.vmap(
        lambda d: jax.jvp(quadrature, (coefficients[0],), (d,)), out_axes=(None, 0)
    )(coefficients[1:])
    exact = jnp.concatenate((val[None], dot))
    norm = differences(exact, table[..., -1])
    if max(norm["max_scaled"]) > 1.0e-8:
        raise ArithmeticError("The final clock disagrees with independent quadrature")
    native = jnp.concatenate((z[0].tau_tab[None], dz[0].tau_tab))
    out = {
        "clock_s": elapsed,
        "attempts": np.asarray(steps).tolist(),
        "endpoint": norm,
        "clock_change": differences(native, table),
        "quadrature_cells": compare(coefficients, shared=table, native=native),
    }
    pack, _ = interfaces(m.PE, Grid())

    @eqx.filter_jit
    def assemble(model, p, dp, values):
        bg, dbg = post(model, p, dp, values)
        return pack((bg, p), (dbg, dp))

    base = pack(z, dz)
    for name, clock in [("reassembled", native), ("shared", table)]:
        physical, time_s = measured(assemble, m, z[1], dz[1], clock)
        out[name] = {
            key: differences(a, b) for key, a, b in zip(FIELDS, base, physical, strict=True)
        }
        out[name]["assembly_s"] = time_s
        if name == "shared":
            np.savez(
                folder / "reclocked.npz",
                rows=next(inputs())[1],
                k=m.PE.k_axis_perturbations,
                **dict(zip(FIELDS, physical, strict=True)),
            )
    return out


def main(folder):
    import modax

    if modax.target != "cpu" or not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise RuntimeError("Select CPU, double precision, and the joint environment")
    folder.mkdir(exist_ok=False, parents=True)
    rows = jnp.asarray(next(inputs())[1][:, :6])
    m = prepare(
        rows,
        grid="sparse",
        implicit_jvp="shared",
        indexed_saves=True,
        compact_history=True,
        row_major=True,
    )
    _, (background, _, _) = stages(m, map_recombination=True)
    z, dz, _ = background(rows, True)
    out = evaluate(m, z, dz, folder)
    (folder / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(out["attempts"], out["endpoint"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    main(args.folder)
