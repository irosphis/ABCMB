"""Conditional HMC vs random walk at one fixed lensed CMB spectrum. No cosmology moves."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dynamics import coordinates, integrator, rw_accept, rw_propose, transition

from fast_proposal import metric
from target import build_target


def main(data, anchor, out, only_rw=False):
    out.mkdir(exist_ok=False, parents=True)
    spec = json.loads(Path(__file__).resolve().parents[1].joinpath("nuisance.json").read_text())
    names, center, scale, score, _ = build_target(data, spec)
    encode, decode = coordinates(names, center, scale, spec)
    with np.load(anchor) as arrays:
        point = arrays["x"][0]
        cube = arrays["c"][0]
    N, block, nblocks, nsteps, dt = 4, 128, 32, 4, 0.37
    t = time.perf_counter()
    F, _ = metric(data, names, spec, point, cube)
    width = []
    for i, p in enumerate(names[6:], 6):
        prior = spec[p]["prior"]
        if prior.get("dist") == "norm":
            width.append(0.0)
        else:
            width.append(
                2 * scale[i] ** 2 / ((center[i] - prior["min"]) * (prior["max"] - center[i]))
            )
    H = F * np.outer(scale[6:], scale[6:]) + np.diag(np.array(width) + 1e-6)
    R = np.linalg.inv(np.linalg.cholesky(H).T)
    np.testing.assert_allclose(R.T @ H @ R, np.eye(21), rtol=1e-9, atol=1e-9)
    fixed = jnp.broadcast_to(jnp.asarray(encode(point)[:6]), (N, 6))

    def transform(z):
        q = jnp.concatenate([fixed, z @ R.T], axis=1)
        x, ld, _, _ = decode(q)
        return x, ld

    cs = jnp.broadcast_to(jnp.asarray(cube), (N, *cube.shape))

    def density(z, spectra):
        x, ld = transform(z)
        s = score(x, spectra)
        target = s.sum(-1) + ld
        return jnp.sum(s[:, 0] + s[:, 1] + s[:, 3] + ld), target

    def evaluate(z, spectra):
        (_, p), g = jax.value_and_grad(density, has_aux=True)(z, spectra)
        return p, g

    z = jax.random.normal(jax.random.PRNGKey(111), (N, 21)) * 0.25
    value, force = jax.block_until_ready(jax.jit(evaluate)(z, cs))
    assert np.isfinite(value).all() and np.isfinite(force).all()
    common = time.perf_counter() - t
    print("common", common, flush=True)
    np.savez(out / "start.npz", point=point, cube=cube, root=R, z=z)
    for method, seed in [("rw", 2209)] if only_rw else [("rw", 2209), ("hmc", 2210)]:
        state = (z, value, force, jax.random.PRNGKey(seed))

        @jax.jit
        def steps(state, spectra):
            verlet = integrator(lambda y: evaluate(y, spectra))

            def step(st, _):
                a, p, g, k = st
                if method == "hmc":

                    def body(carry, _):
                        return verlet(carry, dt), None

                    def path(s, h):
                        return jax.lax.scan(body, s, None, length=nsteps)[0]

                    (a, p, g), k, info = transition(path, (a, p, g), k, dt, 1)
                else:
                    k, keys, b = rw_propose(k, a, 2.38 / np.sqrt(21.0))
                    a, p, info = rw_accept(a, p, b, density(b, spectra)[1], keys)
                return (a, p, g, k), (
                    transform(a)[0][:, 6:],
                    p,
                    info["accept"],
                    info["prob"],
                    info["delta"],
                )

            return jax.lax.scan(step, state, None, length=block)

        records = []
        times = []
        for i in range(nblocks):
            t = time.perf_counter()
            state, info = jax.block_until_ready(steps(state, cs))
            times.append(time.perf_counter() - t)
            assert all(np.isfinite(a).all() for a in info)
            records.append(jax.device_get(info))
            if i == 0 or (i + 1) % 4 == 0:
                print(method, i, round(times[-1], 3), float(info[2].mean()), flush=True)
                x, p, take, prob, delta = [np.concatenate(v) for v in zip(*records)]
                np.savez_compressed(
                    out / f"{method}.npz",
                    x=x,
                    logp=p,
                    accepted=take,
                    prob=prob,
                    delta=delta,
                    times=times,
                    seed=seed,
                    setup=common,
                    names=np.asarray(names[6:]),
                    dt=dt,
                    nsteps=nsteps,
                    block=block,
                )
        assert steps._cache_size() == 1


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", type=Path, default=Path("data"))
    a.add_argument("--anchor", type=Path, required=True)
    a.add_argument("--out", type=Path, default=Path("conditional"))
    a.add_argument(
        "--only-rw",
        action="store_true",
        help="Repeat the same random walk for contention-free timing",
    )
    opt = a.parse_args()
    main(opt.data, opt.anchor, opt.out, opt.only_rw)
