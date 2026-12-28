"""Compare all saved physical moments, reference tangents and controller counts."""

import argparse
import json
from pathlib import Path

import numpy as np


def reference(folder):
    import jax
    import jax.numpy as jnp
    from abcmb.utils.batching import jvp_stage
    from boltzmann import prepare, stages

    folder.mkdir(parents=True, exist_ok=True)
    points = Path(__file__).resolve().parents[2]/"stage/points.json"
    x = jnp.asarray(json.loads(points.read_text())["seed_x"])[:, :6]
    m = prepare(x, grid="sparse", indexed_saves=True, implicit_jvp="shared",
                compact_history=True, row_major=True)
    pe = m.PE
    k = pe.k_axis_perturbations
    _, (background, _, _) = stages(m)
    cols = pe._table_layout()[0]

    def one(q, bg, params, lna):
        y, info = pe.evolution_one_k(q, lna, (bg, params), save_columns=cols, return_stats=True)
        return y, info["num_steps"], info["num_rejected_steps"]

    def map_modes(fn):
        return jax.vmap(jax.vmap(fn, (0, None, None, None)), (None, 0, 0, 0))

    solve = jax.jit(map_modes(one))
    z, _, _ = background(x, False)
    lna = jax.jit(lambda b, p: pe._lna_grid_vmapped(b, p))(*z)
    chunks = np.arange(200).reshape(10, 20).T
    for i, idx in enumerate(chunks):
        y, n, r = jax.device_get(solve(k[idx], *z, lna))
        np.savez(folder/f"chunk{i}.npz", history=y, n=n, r=r, idx=idx)

    differentiated = map_modes(lambda q, b, p, l: pe.evolution_one_k(
        q, l, (b, p), save_columns=cols))

    @jax.jit
    def tangent(waves, z, dz):
        def evolve(b, p):
            return differentiated(waves, b, p, pe._lna_grid_vmapped(b, p))
        return jvp_stage(evolve, z, dz)

    z, dz, _ = background(x, True)
    for i, idx in enumerate(chunks):
        y, dy = jax.device_get(tangent(k[idx], z, dz))
        np.savez(folder/f"dual{i}.npz", history=y, d=dy, idx=idx)


def compare(root, native):
    stats = np.load(root/"forward_stats.npy")
    np.testing.assert_array_equal(stats, np.load(root/"dual_stats.npy"))
    assert np.all(stats[..., 0] == 0) and np.all(stats[..., 3] == 500)
    trials, rejects = np.empty((2, 200), int), np.empty((2, 200), int)
    numerator = np.zeros((6, 2, 200))
    denominator = np.empty_like(numerator)
    labels = ["forward", "dual_value", "omega_b", "omega_c", "h", "tau"]
    for i, idx in enumerate(np.arange(200).reshape(10, 20).T):
        with (np.load(native/f"chunk{i}.npz") as primal,
              np.load(native/f"dual{i}.npz") as dual):
            np.testing.assert_array_equal(primal["idx"], idx)
            np.testing.assert_array_equal(dual["idx"], idx)
            trials[:, idx], rejects[:, idx] = primal["n"], primal["r"]
            ref = np.concatenate((primal["history"][None], dual["history"][None], dual["d"]))
        a = np.load(root/f"forward{i}.npy")
        b = np.load(root/f"dual{i}.npy")
        np.testing.assert_array_equal(a[0], b[0])
        test = np.concatenate((a, b))
        assert test.shape == ref.shape == (6, 2, 10, 500, 25)
        assert np.isfinite(test).all() and np.isfinite(ref).all()
        numerator[:, :, idx] = np.linalg.norm(test-ref, axis=(-2, -1))
        denominator[:, :, idx] = np.linalg.norm(ref, axis=(-2, -1))
    assert np.all(denominator > 0)
    errors = {}
    for j, name in enumerate(labels):
        ratios = numerator[j]/denominator[j]
        errors[name] = dict(
            relative_l2=float(np.linalg.norm(numerator[j])/np.linalg.norm(denominator[j])),
            median=float(np.median(ratios)), p99=float(np.quantile(ratios, .99)),
            max=float(np.max(ratios)),
            worst_input=list(map(int, np.unravel_index(ratios.argmax(), ratios.shape))))
    return dict(native_trials=int(trials.sum()), native_rejects=int(rejects.sum()),
                cuda_trials=int(stats[..., 1].sum()), cuda_rejects=int(stats[..., 2].sum()),
                changed_counts=int(np.sum(trials != stats[..., 1])),
                max_count_change=int(abs(trials-stats[..., 1]).max()), errors=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("--gpu", type=Path)
    opts = parser.parse_args()
    if opts.gpu is None:
        reference(opts.native)
    else:
        print(json.dumps(compare(opts.gpu, opts.native), indent=2, allow_nan=False))
