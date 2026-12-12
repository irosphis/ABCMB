"""Check the optional sampler extension against previously computed, exact spectra.
Stop at the first proposal for which no matching GPU solve is available.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sample import SEED, kernel, load_fast
from target import build_target


def run(data):
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    schema = json.loads(Path(__file__).with_name("nuisance.json").read_text())
    names, initial, scale, score, _ = build_target(data, schema)
    table = load_fast("fast/proposal.npz", names, schema)
    states = []
    for i in range(3):
        with np.load(f"out/scan_{i}.npz") as z:
            states.append(dict(z.items()))
    d = {k: np.concatenate([s[k] for s in states]) for k in states[0]}

    def block(state, candidates, active, proposal):
        def step(st, inputs):
            candidate, init = inputs

            def theory(x):
                return candidate

            return kernel(theory, score, jnp.asarray(scale), proposal)(st, init)

        return jax.lax.scan(step, state, (candidates, active))

    batch = jax.jit(block)
    x = d["x"][0]
    start = (jnp.array(x), jnp.zeros((2, 4)), jnp.zeros((2, 4, 2509)), jax.random.PRNGKey(SEED))
    candidates = (jnp.asarray(d["spectra"]), jnp.asarray(d["pp"]))
    out = {}
    for name, M in [("original", None), ("correlated", table)]:
        _, h = batch(start, candidates, d["init"], M)
        h = jax.device_get(h)
        same = np.max(abs(h["proposal"][:, :, :6] - d["proposal"][:, :, :6]), axis=(1, 2)) <= 1e-12
        n = int(np.flatnonzero(np.r_[~same, True])[0])
        # Never use anything past the first missing cosmological spectrum.
        assert n >= 2
        if M is None:
            assert n == 6
            np.testing.assert_array_equal(h["fast"], d["fast"])
            np.testing.assert_allclose(h["x"], d["x"], rtol=0, atol=1e-12)
        old = x.copy()
        cube = d["spectra"][0]
        c = d["score"][0]
        rng = jax.random.PRNGKey(SEED)
        for i in range(1, n):
            for m in range(5):
                rng, b = jax.random.split(rng)
                noise = np.stack(
                    [
                        np.asarray(jax.random.normal(k, (27,), dtype=jnp.float64))
                        for k in jax.random.split(b, 2)
                    ]
                )
                p = old.copy()
                if m:
                    p[:, 6:] += (
                        noise[:, 6:] * scale[6:] if M is None else noise[:, 6:] @ np.asarray(M[0]).T
                    )
                else:
                    p[:, :6] += noise[:, :6] * scale[:6]
                    np.testing.assert_allclose(h["proposal"][i], p, rtol=0, atol=1e-12)
                inside = np.all((p[:, 6:] >= table[1]) & (p[:, 6:] <= table[2]), axis=1)
                v = np.array(
                    score(np.where(inside[:, None], p, old), cube if m else d["spectra"][i]),
                    copy=True,
                )
                v[~np.asarray(inside), -1] = -np.inf
                np.testing.assert_allclose(v, h["tested"][i, m], rtol=0, atol=1e-6)
                rng, b = jax.random.split(rng)
                logu = np.log(
                    [
                        float(jax.random.uniform(k, (), dtype=jnp.float64))
                        for k in jax.random.split(b, 2)
                    ]
                )
                take = logu < (v - c).sum(1)
                np.testing.assert_array_equal(take, h["fast"][i, m - 1] if m else h["slow"][i])
                c = np.where(take[:, None], v, c)
                old = np.where(take[:, None], p, old)
                if m == 0:
                    cube = np.where(take[:, None, None], d["spectra"][i], cube)
            np.testing.assert_allclose(old, h["x"][i], rtol=0, atol=1e-12)
        out[name] = dict(
            verified_rounds=n - 1,
            decisions=(n - 1) * 10,
            slow=int(h["slow"][1:n].sum()),
            fast=int(h["fast"][1:n].sum()),
        )
        print(name, out[name])
    Path("fast/scan-check.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    run(ap.parse_args().data)
