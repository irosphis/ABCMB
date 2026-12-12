"""CPU-only conditional experiment. The cosmology and its exact saved ABCMB spectrum stay fixed."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.mcmc.proposal import static_binomial_sampling

from fast_proposal import metric
from target import build_target

N = 4
BLOCK = 128
STEPS = 4096
SEED = 20261212
OUT = Path("fast")


def main(data):
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    OUT.mkdir(exist_ok=True)
    spec = json.loads(Path(__file__).with_name("nuisance.json").read_text())
    names, center, scale, score, _ = build_target(data, spec)
    with np.load("out/scan_0.npz") as src:
        point = src["x"][0, 0].copy()
        cube = src["spectra"][0, 0].copy()
        anchor = src["score"][0, 0].copy()
    np.testing.assert_allclose(center[6:], point[6:], atol=1e-12)
    t = time.perf_counter()
    F, W = metric(data, names, spec, point, cube)
    print("metric s", time.perf_counter() - t, flush=True)
    d = len(W)
    stepsize = 2.38 / np.sqrt(d)
    A = np.diag(scale[6:])
    budget = stepsize**2 * d
    B = A * np.sqrt(budget / np.trace(A.T @ F @ A))
    variants = {"original": A, "rescaled": B, "correlated": W * stepsize}
    np.savez(OUT / "proposal.npz", point=point, F=F, names=np.asarray(names[6:]), **variants)
    prior = [spec[n]["prior"] for n in names[6:]]
    lo = jnp.asarray([p.get("min", -np.inf) for p in prior])
    hi = jnp.asarray([p.get("max", np.inf) for p in prior])
    xs = jnp.tile(jnp.asarray(point), (N, 1))
    cubes = jnp.broadcast_to(jnp.asarray(cube), (N, *cube.shape))
    c = score(xs, cubes)
    np.testing.assert_allclose(c[0], anchor, rtol=0, atol=1e-6)
    initial = (xs, c, jax.random.PRNGKey(SEED))

    @jax.jit
    def block(state, M, spectra):
        def advance(st, _):
            x, c, rng = st
            rng, kn, ku = jax.random.split(rng, 3)
            q = x[:, 6:] + jax.random.normal(kn, (N, d), dtype=x.dtype) @ M.T
            inside = jnp.all((q >= lo) & (q <= hi), axis=-1)
            # Avoid sqrt() at unphysical foreground amplitudes outside the prior.
            p = x.at[:, 6:].set(jnp.where(inside[:, None], q, x[:, 6:]))
            new = score(p, spectra)
            ratio = jnp.where(inside, (new - c).sum(-1), -jnp.inf)
            keys = jax.random.split(ku, N)

            def mh(key, r):
                _, (take, _, _) = static_binomial_sampling(key, r, False, True)
                return take

            take = jax.vmap(mh)(keys, ratio)
            x = jnp.where(take[:, None], p, x)
            c = jnp.where(take[:, None], new, c)
            return (x, c, rng), (x[:, 6:], take, inside, c, jnp.isfinite(new).all())

        return jax.lax.scan(advance, state, None, length=BLOCK)

    for label, M in variants.items():
        state = initial
        series = []
        t = time.perf_counter()
        for i in range(STEPS // BLOCK):
            state, trace = jax.block_until_ready(block(state, jnp.asarray(M), cubes))
            series.append(jax.device_get(trace))
            assert trace[-1].all()
        x, a, inside, logp, ok = [np.concatenate(rows) for rows in zip(*series)]
        assert np.isfinite(logp).all() and not np.any(a & ~inside)
        np.savez_compressed(OUT / f"{label}.npz", x=x, accepted=a, inside=inside, logp=logp)
        print(label, x.shape, a.mean(), time.perf_counter() - t, flush=True)
    assert block._cache_size() == 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    main(ap.parse_args().data)
