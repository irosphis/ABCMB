"""Test the real compiled direct-HMC kernel on a normal density with a jump at zero."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .direct_hmc import block, value_force

CHAINS, DIMS = 4, 6
BURN, RETAINED, BATCH = 512, 8192, 128
SEED = 369137


def identity(x):
    return x, jnp.broadcast_to(jnp.eye(DIMS)[:, None, :], (DIMS, CHAINS, DIMS))


def decode(z):
    return z, jnp.zeros(len(z)), jnp.ones_like(z), jnp.zeros_like(z)


def run(height):
    def score(x, c):
        smooth = -0.5 * (c * c).sum(-1)
        zero = jnp.zeros_like(smooth)
        return jnp.stack(
            [smooth, zero, jnp.where(c[:, 0] >= 0, jnp.log(height), 0.0), zero], axis=-1
        )

    fn = value_force(identity, score, decode, independent=True)
    root = jnp.eye(DIMS)
    key, start = jax.random.split(jax.random.PRNGKey(SEED))
    z = jax.random.normal(start, (CHAINS, DIMS))
    value, force, parts, *_ = fn(z, root)
    np.testing.assert_allclose(force, -z, atol=1.0e-14, rtol=1.0e-14)
    step = block(fn, steps=3, count=BURN + RETAINED)

    @jax.jit
    def simulate(initial):
        _, log = step(initial, 0.45, root)
        return log["z"][BURN:, :, 0], log["accepted"][BURN:], log["delta"][BURN:]

    x, accepted, logratio = jax.device_get(simulate((key, z, value, force, parts)))
    assert np.isfinite(x).all() and np.isfinite(logratio).all()
    summary = dict(
        height=height, acceptance=float(accepted.mean()), by_chain=(x >= 0).mean(axis=0).tolist()
    )
    for label, samples, truth in [
        ("positive", x >= 0, height / (height + 1)),
        ("mean", x, np.sqrt(2.0 / np.pi) * (height - 1) / (height + 1)),
        ("second_moment", x * x, 1.0),
    ]:
        b = samples.reshape(-1, BATCH, CHAINS).mean(1)
        err = b.std(ddof=1) / np.sqrt(b.size)
        observed = samples.mean()
        summary[label] = dict(
            expected=float(truth), observed=float(observed), batch_mcse=float(err)
        )
        if not abs(observed - truth) < 5 * err:
            raise ArithmeticError(summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use the independent x64 CPU environment")
    result = dict(
        seed=SEED,
        chains=CHAINS,
        dimensions=DIMS,
        burn=BURN,
        retained_per_chain=RETAINED,
        batch=BATCH,
        dt=0.45,
        steps=3,
        with_jump=run(4.0),
        without_jump=run(1.0),
    )
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(result)
