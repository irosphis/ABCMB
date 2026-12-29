"""Reproduce the paired CPU background timing and tabulated physics checks."""

import argparse
import json
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.batching import jvp_stage
from atomic_rates import specialize
from boltzmann import prepare, stages
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from .background import encode
from .cell_integrals import prefix, tail
from .clock_reference import compare
from .measure import inputs
from .trial_history import FIELDS


def physical(column, name):
    z, dz, _ = column
    return np.asarray(jnp.concatenate([getattr(z[0], name)[None], getattr(dz[0], name)]))


def error(a, reference):
    if a.shape != reference.shape or not np.isfinite(a).all() or not np.isfinite(reference).all():
        raise ArithmeticError("Missing physical values or incompatible columns")
    return (abs(a - reference) / (1 + abs(reference))).reshape(len(a), -1).max(-1)


@eqx.filter_jit
def visibility(z, dz, order):
    """Reintegrate the same ionization history, holding the HyRex solution fixed."""

    def one(bg, p):
        _, grid = tail(bg.lna_tau_tab, -10.0)
        rate = lambda t: 1.0 / bg.tau_c(t, p) / bg.aH(t, p)
        return jnp.exp(-prefix(rate, grid, order, reverse=True)[1:])

    a, b = jvp_stage(jax.vmap(one), z, dz)
    return jnp.concatenate([a[None], b])


def analyze(model, seed, samples, folder, order=4):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise RuntimeError("Use the double-precision CPU environment")
    if samples.ndim != 3 or samples.shape[1:] != (2, 6) or not len(samples):
        raise ValueError("Supply pairs of six-parameter rows")
    pack = eqx.filter_jit(interfaces(model.PE, Grid())[0])
    runs = {
        key: stages(model, map_recombination=True, late_tau=True, integral_order=n)[1][0]
        for key, n in (("cells", order), ("native", 0))
    }
    report = dict(order=order, cold={}, times={}, rows=len(samples) * 2)

    def call(key, row):
        x = jax.device_put(row)
        begin = time.perf_counter()
        result = jax.block_until_ready(runs[key](x, True))
        return result, time.perf_counter() - begin

    for key in runs:
        example, report["cold"][key] = call(key, seed)
        z, dz, _ = example
        report["times"][key] = []
        reference = compare(encode(model.PE, z, dz), physical=physical(example, "tau_tab"))
        report[key + "_clock"] = reference["physical"]
        values = jax.block_until_ready(pack(z, dz))
        if not all(np.isfinite(a).all() for a in values):
            raise ArithmeticError("Invalid initial values or histories")
        np.savez(
            folder / (key + "-inputs.npz"),
            x=seed,
            k=model.PE.k_axis_perturbations,
            **dict(zip(FIELDS, values, strict=True)),
        )
        if key == "cells":
            refined = np.asarray(visibility(z, dz, 16))
            aligned = physical(example, "expmkappa_tab")[..., -refined.shape[-1] :]
            report["opacity_change"] = error(aligned, refined).tolist()

    fields = (
        "tau_tab",
        "expmkappa_tab",
        "z_reion",
        "lna_rec",
        "rA_rec",
        "lna_transfer_start",
        "lna_visibility_stop",
    )
    delta = {k: np.zeros(5) for k in fields}
    for i, row in enumerate(samples):
        output = {}
        for key in list(runs)[:: 1 if i % 2 else -1]:
            output[key], dt = call(key, row)
            report["times"][key].append(dt)
        for k in fields:
            diff = error(physical(output["cells"], k), physical(output["native"], k))
            delta[k] = np.maximum(delta[k], diff)
    report["max_error"] = {k: v.tolist() for k, v in delta.items()}
    report["median_s"] = {k: float(np.median(t)) for k, t in report["times"].items()}
    report["mean_s"] = {k: float(np.mean(t)) for k, t in report["times"].items()}
    return report


def main(positions, out, order):
    out.mkdir(exist_ok=False, parents=True)
    seed = jnp.asarray(next(inputs())[1][:, :6])
    model = specialize(
        prepare(
            seed,
            grid="sparse",
            implicit_jvp="shared",
            indexed_saves=True,
            compact_history=True,
            row_major=True,
        )
    )
    with np.load(positions, allow_pickle=False) as f:
        rows = f["x"]
    if rows.shape[-1] != 27 or rows.size < 27 * 48:
        raise ValueError("Expected the matched posterior fixture in physical coordinates")
    pairs = rows.reshape(-1, 27)[:48, :6].reshape(24, 2, 6)
    report = analyze(model, seed, pairs, out, order)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["median_s"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("positions", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--order", type=int, choices=[2, 4, 8], default=4)
    main(**vars(cli.parse_args()))
