"""Measure adaptive work per trajectory at the two saved initial cosmologies."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import prepare, stages


def summarize(steps):
    """Fraction of padded step slots with useful work for contiguous groups."""
    summary = {}
    for size in (100, 50, 25, 10, 1):
        blocks = steps.reshape(-1, size, 2)
        maxima = blocks.max(axis=(1, 2))
        slots = int(maxima.sum() * size * 2)
        summary[size] = dict(slots=slots, used_fraction=float(steps.sum() / slots),
                             sequential_iterations=int(maxima.sum()))
    return summary


def measure(mode="cyclic"):
    fixture = Path(__file__).resolve().parents[1] / "stage" / "points.json"
    rows = jnp.asarray(json.loads(fixture.read_text())["seed_x"])[:, :6]
    assert rows.dtype == jnp.float64
    model = prepare(rows, grid="sparse", indexed_saves=True, implicit_jvp=mode,
                    compact_history=True, row_major=True)
    pe = model.PE
    _, (background, _, _) = stages(model)
    args, _, _ = background(rows, False)
    loga = pe._lna_grid_vmapped(*args)
    cols, _ = pe._table_layout()

    def one(k, times, inputs):
        y, stats = pe.evolution_one_k(k, times, inputs, save_columns=cols, return_stats=True)
        return stats["num_steps"], stats["num_rejected_steps"], jnp.isfinite(y).all()

    pairs = jax.vmap(one, in_axes=(None, 0, 0))
    slab = jax.jit(jax.vmap(pairs, in_axes=(0, None, None)))
    modes = pe.k_axis_perturbations
    assert len(modes) == 200 and jnp.all(jnp.diff(modes) > 0)
    results = []
    for group in modes.reshape(2, 100):
        results.append(jax.device_get(slab(group, loga, args)))
    steps, rejected, finite = map(np.concatenate, zip(*results, strict=True))
    assert finite.all() and np.all(steps > rejected)
    return dict(device=jax.devices()[0].device_kind, jax=jax.__version__,
                min_steps=int(steps.min()), max_steps=int(steps.max()), mean_steps=float(steps.mean()),
                total_steps=int(steps.sum()), rejected=int(rejected.sum()),
                groups=summarize(steps), k=modes.tolist(), steps=steps.tolist(),
                rejected_by_mode=rejected.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--implicit-mode", choices=("cyclic", "shared"), default="cyclic")
    args = parser.parse_args()
    result = measure(args.implicit_mode)
    result["implicit_mode"] = args.implicit_mode
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
    print(result["groups"])
