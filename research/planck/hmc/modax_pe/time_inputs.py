"""Build independent physical source fixtures for the common-grid time contraction."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from projection import channels, long_waves, shared_sky, wave_sum
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from . import evolution, pipeline, source_moments
from .common_endpoints import FIDUCIAL
from .endpoint_batch import read
from .source_replay import measure, setup
from .step_limit import describe
from .thermal_values import producer


def selected_groups(path, pairs):
    """Spread adjacent pairs across 32 chains and the whole held-out interval."""
    x, _, _, source = read(path, population=True)
    if not 2 <= pairs <= len(x):
        raise ValueError("Choose from the held-out groups without replacement")
    a = np.arange(pairs)
    groups = np.linspace(0, len(x) - 1, pairs, dtype=int)
    # Alternate between the two halves of the population even for an even stride.
    groups = 2 * (groups // 2) + a % 2
    slots = (a // 2) % 8
    if len(np.unique(groups)) != pairs:
        raise ValueError("Selected a duplicate group")
    return x.reshape(-1, 8, 2, 27)[groups, slots], groups, slots, source


def capture(model, x, output, metadata):
    ss = model.SS
    spec = shared_sky.Schedule(bounded=True, reduce_waves=True)
    config = evolution.Options(compact=True, early_system=True, drop_frozen=True, scan_phases=True)
    thermal = producer(model, "opacity", thermal_lu=True)
    encode, _ = interfaces(model.PE, Grid())
    direct, decoder = source_moments.build(model.PE, ss, 2, config)
    solve = jax.jit(direct)
    initial = jnp.broadcast_to(jnp.asarray(FIDUCIAL), (2, 6))
    (ref, _, _), init_s = measure(thermal, initial, False)
    times = encode(ref, None)[-1]
    chi, weight = (x[0] for x in pipeline.geometry(ss, ref, times))
    small, low = long_waves.make(ss, chi, spec, width=128, cuda=False)
    np.savez(
        output / "grid.npz",
        chi=chi,
        measure=weight,
        k=ss.k_axis_transfer,
        m=ss.k_node_matrix,
        idx=ss.lensing_ells_indices,
        pol=ss.scale_pol,
        pivot=ss.k_pivot,
        angle=ss.lensing_ells,
        out=ss.ells,
    )
    metadata["grid_sha256"] = hashlib.sha256((output / "grid.npz").read_bytes()).hexdigest()
    metadata.update(thermal_init_s=init_s, options=asdict(config), fiducial=FIDUCIAL, pairs=[])

    def potential(t, b, p):
        return ss.lensing_Cl(ss.lensing_ells, t, b, p)

    def fields(t, b, p):
        f, dist, _ = channels.coarse(ss, t, b, p)
        return shared_sky.shift_time(f, dist, chi, weight, spec)

    @jax.jit
    def observe(h, times, z):
        pt, _ = decoder(h, times, z, None)
        pp = jax.lax.map(lambda xs: potential(*xs), (pt, *z))
        shifted, s = jax.vmap(fields)(pt, *z)
        small_tr = low(small, z, None, pt, None)
        tail = wave_sum.weights(ss, s, None, z[1], None, 128, tail=True)
        main = wave_sum.weights(ss, s, None, z[1], None, 128)
        return dict(
            pp=pp, fields=shifted, s=s, low=wave_sum.integrate(small_tr, tail)[0], w=main[0]
        )

    for j, rows in enumerate(x):
        (z, _, _), heat = measure(thermal, jnp.asarray(rows[:, :6]), False)
        state, enc = measure(encode, z, None)
        (h, status, work), elapsed = measure(solve, *state, z, None)
        if np.any(np.asarray(status[..., 0])) or not np.all(
            np.asarray(status[..., 3]) == h.shape[3]
        ):
            raise ArithmeticError("Incomplete trajectory or failed physical solve")
        data, post = measure(observe, h, state[-1], z)
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ArithmeticError("Nonfinite observation or out-of-domain distance")
        dest = output / f"pair{j:03d}.npz"
        np.savez(dest, rows=rows, **data)
        record = dict(
            index=j,
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            steps=np.asarray(work, dtype=np.int64).sum(axis=(0, 1)).tolist(),
            thermal_s=heat,
            encode_s=enc,
            solve_s=elapsed,
            observe_s=post,
        )
        metadata["pairs"].append(record)
        (output / "index.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        print("Saved pair", j, elapsed, post, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("positions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=int, default=16)
    args = p.parse_args()
    kernel = describe()
    if (
        not kernel.get("physical_sources")
        or jax.default_backend() != "cpu"
        or not jax.config.x64_enabled
    ):
        raise ValueError("Use CPU FP64 and the isolated physical source overlay")
    rows, groups, slots, src = selected_groups(args.positions, args.pairs)
    metadata = dict(
        kernel=kernel,
        jax=jax.__version__,
        source_sha256=src,
        groups=groups.tolist(),
        pair_slots=slots.tolist(),
        target_pairs=args.pairs,
        input_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    model, metadata["setup_s"] = measure(setup, jnp.asarray(rows[0, :, :6]))
    capture(model, rows, args.output, metadata)


if __name__ == "__main__":
    main()
