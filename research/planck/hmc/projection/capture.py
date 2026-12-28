"""Export physical ABCMB source arrays from two full-resolution seeds."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import bessel
from boltzmann import prepare, stages


def capture(output):
    root = Path(__file__).resolve().parents[1]
    x = jnp.asarray(json.loads((root / "stage/points.json").read_text())["seed_x"])[:, :6]
    model = prepare(x, grid="sparse", implicit_jvp="cyclic", indexed_saves=True,
                    compact_history=True, row_major=True)
    _, (background, evolve, _) = stages(model)
    args, _, _ = background(x, False)
    pt, _ = jax.block_until_ready(evolve(args, None))
    print("Evolved both cosmologies", flush=True)
    ss = model.SS
    idx = ss.lensing_ells_indices
    # Cover the low multipoles, the first acoustic peak and the damping tail.
    ell = np.asarray(bessel.table_ells(idx))
    targets = [2, 10, 30, 100, 220, 400, 600, 800, 1000, 1250, 1500, 1750,
               2000, 2250, 2500, 2750, 3000]
    selected = idx[np.unique([np.argmin(abs(ell - v)) for v in targets])]

    def extract(table, bg, params):
        fields, ah, tau, weights, tau0 = ss._transfer_sources(table, bg, params)
        native = jax.vmap(ss.Cl_one_ell, in_axes=(0, None, None, None))(selected, table, bg, params)
        return dict(channels=jnp.stack(fields), chi=tau0 - tau, measure=weights / ah,
                    amplitude=params["A_s"], tilt=params["n_s"], native=jnp.stack(native))

    fields = jax.jit(jax.vmap(extract))(pt, *args)
    arrays = jax.device_get(dict(**fields, k=ss.k_axis_transfer, indices=selected,
                                ell=bessel.table_ells(selected), x=x, pivot=ss.k_pivot))
    assert all(np.isfinite(a).all() for a in arrays.values())
    np.savez(output, **arrays)
    print("Captured", arrays["channels"].shape, arrays["ell"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    capture(parser.parse_args().output)
