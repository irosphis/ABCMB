"""Run the nested integrator on a discontinuous joint density with known moments."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import direct_hmc, kick_groups


def run():
    chains, slow_steps, fast_steps = 16, 1, 4
    seed, burn, retained = 25071986, 256, 4096
    rho, height, dt = 0.35, 1.2, 1.16

    def decode(x):
        return x, jnp.zeros((len(x),), x.dtype), None, None

    def value(x, bias, *, queue=()):
        return (x[:, 0] + bias)[:, None, None] * jnp.array([0.0, 0.0, 1.0])

    def joint(x, bias, *, queue):
        c = value(x, bias)
        # A deliberately biased optical model, evaluated only at slow midpoints.
        jac = jnp.zeros((6, *c.shape)).at[0, :, 0, 2].set(1.0)
        return c, jac

    def score(x, c):
        a = c[:, 0, 2]
        b = x[:, 6] - rho * a
        gaussian = -0.5 * jnp.sum(x * x, axis=1)
        change = 0.5 * (x[:, 6] ** 2 - b**2)
        jump = -height * (a * b > 0)
        return jnp.stack((change, jnp.zeros_like(a), jump, gaussian), axis=1)

    z = jnp.zeros((chains, 27), dtype=jnp.float64)
    base = score(z, value(z, 0.0))
    orbit = kick_groups.interleave(
        z,
        z,
        4,
        decode,
        joint,
        value,
        score,
        join_values=True,
        grid_kicks=True,
        inner_steps=fast_steps,
    )
    kernel = direct_hmc.block(None, steps=slow_steps, count=burn + retained, orbit=orbit)

    @jax.jit
    def sample(key, state):
        q = (key, state, base.sum(1), state, base)
        _, log = kernel(q, dt, jnp.eye(27), 0.16, 0.0)
        return log["z"][burn:, :, (0, 6)], log["accepted"][burn:]

    raw, accept = jax.device_get(sample(jax.random.PRNGKey(seed), z))
    a, x = raw.transpose(2, 0, 1)
    b = x - rho * a
    target = dict(
        same_sign=1 / (1 + np.exp(height)),
        cross=-2 / np.pi * np.tanh(height / 2),
        mean_a=0.0,
        mean_b=0.0,
        second_a=1.0,
        second_b=1.0,
    )
    values = dict(
        same_sign=a * b > 0, cross=a * b, mean_a=a, mean_b=b, second_a=a * a, second_b=b * b
    )
    results = {}
    for k, val in values.items():
        chains_mean = val.mean(0)
        mcse = chains_mean.std(ddof=1) / np.sqrt(chains)
        err = float(abs(val.mean() - target[k]))
        if not np.isfinite(mcse) or err > 5 * mcse or err > 0.033:
            raise ArithmeticError((k, val.mean(), target[k], mcse))
        results[k] = dict(measured=float(val.mean()), expected=float(target[k]), mcse=float(mcse))
    return dict(
        seed=seed,
        chains=chains,
        discard=burn,
        retained_per_chain=retained,
        dt=dt,
        physical_calls=slow_steps,
        nuisance_substeps=fast_steps,
        rho=rho,
        height=height,
        force_bias=0.16,
        accepted=int(accept.sum()),
        transitions=int(accept.size),
        platform=jax.default_backend(),
        moments=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    result = run()
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
