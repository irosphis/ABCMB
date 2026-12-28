"""Evaluate Schur arithmetic on a common background and two physical Planck inputs."""

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import prepare, stages
from score import make_force, pullback
from target import build_target


def evaluate(data, out):
    out.mkdir(exist_ok=False, parents=True)
    root = Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "stage/points.json").read_text())
    spec = json.loads((root.parent / "nuisance.json").read_text())
    names, _, scale, score, _ = build_target(data, spec)
    assert names == fixture["names"] and jax.config.x64_enabled
    np.testing.assert_array_equal(scale, fixture["scale"])
    x = jnp.asarray(fixture["seed_x"])
    model = prepare(x[:, :6], grid="sparse", implicit_jvp="cyclic", indexed_saves=True,
                    compact_history=True, row_major=True)
    _, (background, _, project) = stages(model)
    args, dargs, dp = jax.block_until_ready(background(x[:, :6], True))
    print("Shared background ready", flush=True)
    force = make_force(score)
    results = dict(device=jax.devices()[0].device_kind, jax=jax.__version__, scale=scale.tolist())
    for mode in ("fp64", "mixed", "fp32"):
        print("Evaluating", mode, flush=True)
        # Reuse the compiled background, spectra and scoring functions.
        # Only the perturbation solve consults this static setting.
        m = eqx.tree_at(lambda obj: obj.PE.specs["linear_precision"], model, mode)
        _, (_, evolve, _) = stages(m)
        pt, dpt = jax.block_until_ready(evolve(args, dargs))
        print("Perturbations ready", flush=True)
        c, jac = jax.block_until_ready(project(args, dargs, dp, pt, dpt))
        parts, gx, gc = force(x, c)
        g = pullback(gx, gc, jac)
        arrays = jax.device_get(dict(x=x, c=c, jac=jac, parts=parts, force=g))
        assert all(np.isfinite(a).all() for a in arrays.values()), mode
        print(mode, arrays["parts"][:, :3].sum(axis=1), flush=True)
        np.savez(out / (mode + ".npz"), **arrays)
        (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
        del pt, dpt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    evaluate(options.data, options.out)
