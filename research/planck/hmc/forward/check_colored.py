"""Test the compressed stage factors on physical evolution and all six spectral directions."""

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import prepare, stages
from common import fixture, measured, save, snapshot
from score import make_force, pullback
from target import build_target


def run(out, data):
    x = jnp.asarray(fixture()[0])
    hmc = Path(__file__).resolve().parents[1]
    spec = json.loads((hmc.parent / "nuisance.json").read_text())
    names, _, scale, score, _ = build_target(data, spec)
    force = make_force(score)
    report = dict(device=jax.devices()[0].device_kind, names=names, scale=scale.tolist())
    model, report["prepare"] = measured(lambda: prepare(
        x[:, :6], grid="sparse", indexed_saves=True, implicit_jvp="colored",
        compact_history=True, row_major=True))
    _, (bg, _, project) = stages(model)
    snapshot(out, report)
    (z, dz, dp), report["background"] = measured(bg, x[:, :6], True)
    print("Background ready", flush=True)
    for kind in ("colored", "shared"):
        m = eqx.tree_at(lambda obj: obj.PE.specs["implicit_jvp"], model, kind)
        _, (_, solve, _) = stages(m)
        (pt, dpt), report[kind + "_evolve"] = measured(solve, z, dz)
        print(kind, "perturbations", report[kind + "_evolve"], flush=True)
        (c, jac), report[kind + "_project"] = measured(project, z, dz, dp, pt, dpt)
        parts, gx, gc = force(x, c)
        save(out, kind, x=x, c=c, jac=jac, parts=parts, force=pullback(gx, gc, jac))
        snapshot(out, report)
        print(kind, parts[:, :3].sum(axis=-1), flush=True)
        del pt, dpt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.data)
