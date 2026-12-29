"""Test the retained force against modax at the original eight FP64 physical inputs."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from dynamics import coordinates, amplitude_coordinates
from target import build_target
from foreground import triangular_root
from score import make_force
from lowe_force import LowEForce

from .direct_hmc import value_force
from .conditional_step import build


def run(data, forces, metric, output):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Require an independent CPU JAX process with double precision enabled")
    start = time.monotonic()
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(data, spec)
    encode, decode = amplitude_coordinates(*coordinates(names, center, scale, spec), center, scale)
    low = LowEForce.read(data, names)
    with np.load(forces / "full_000.npz", allow_pickle=False) as inputs:
        rows, c, parts = [jnp.asarray(inputs[k]) for k in ("rows", "c", "parts")]
    jac = []
    for i in (0, 4):
        with np.load(forces / f"columns_full_{i}.npz", allow_pickle=False) as f:
            jac.append(f["jac"])
    jac = jnp.asarray(np.concatenate(jac, axis=1))
    seed = 821379
    shift = jnp.asarray(encode(rows))
    z = jnp.zeros_like(rows)
    with np.load(metric, allow_pickle=False) as inputs:
        root = triangular_root(inputs["root"])

    def physical(z):
        return decode(z + shift)

    # Evaluate the original by_forward_mode reduction on the exact JVPs
    # at the stored input only. Neither the sky nor its columns move.
    control = value_force(lambda u, sky, j: (sky, j), score, physical, independent=True, lowe=low)
    lp, g, components, _, x, _ = jax.jit(control)(z, root, c, jac)
    np.testing.assert_allclose(components, parts, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(x, rows, atol=1e-11, rtol=0.0)
    conditional, _ = build(
        data,
        names,
        center,
        spec,
        score,
        512,
        seed,
        shift,
        encode,
        decode,
        refresh=make_force(score, low),
    )

    def step(state, index):
        choose = (index + jnp.arange(len(rows))) % 3 != 0
        flag = choose[None, :, None, None]
        old = (
            jnp.where(choose[:, None, None], jnp.nan, c),
            state[6],
            jnp.where(flag, jnp.nan, jac),
        )
        new, trace = conditional(
            state[:5],
            old,
            jnp.where(choose[:, None, None], c, jnp.nan),
            choose,
            root,
            jnp.asarray(False),
            columns=jnp.where(flag, jac, jnp.nan),
        )
        val, ref, comp, _, xx, _ = control(new[1], root, c, jac)
        return new, dict(
            accepted=trace["fg_accept"],
            valid=trace["fg_valid"],
            counts=trace["fg_count"],
            value=jnp.max(abs(new[2] - val)),
            parts=jnp.max(abs(new[4] - comp)),
            fixed=jnp.max(abs(xx[:, :9] - rows[:, :9])),
            force=jnp.max(abs(new[3] - ref)),
            rel=jnp.max(jnp.linalg.norm(new[3] - ref, axis=-1) / jnp.linalg.norm(ref, axis=-1)),
            same=(c == new[5]).all() & (jac == new[7]).all(),
        )

    state = jax.random.PRNGKey(seed), z, lp, g, parts, c, jnp.asarray(0, jnp.int32), jac
    _, h = jax.device_get(jax.jit(lambda s: jax.lax.scan(step, s, jnp.arange(32)))(state))
    report = {k: float(np.max(h[k])) for k in ("value", "parts", "fixed", "force", "rel")}
    report.update(
        attempts=int(h["accepted"].size),
        accepted=int(h["accepted"].sum()),
        empty=int((h["counts"] == 0).sum()),
        same=bool(h["same"].all()),
        valid=bool(h["valid"].all()),
        elapsed=time.monotonic() - start,
    )
    if not (
        report["same"]
        and report["valid"]
        and report["rel"] < 1e-8
        and report["fixed"] < 1e-10
        and report["value"] < 1e-8
    ):
        raise ArithmeticError("Cached force or retained state is inconsistent")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "forces", "metric", "output"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
