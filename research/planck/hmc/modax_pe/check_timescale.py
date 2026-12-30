"""Run the nested integrator on a discontinuous joint density with known moments."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import direct_hmc, kick_groups


def run(*, separate=False, pilot=False, linear=False):
    if linear and not pilot:
        raise ValueError("A varying response needs pilot kicks")
    if pilot and not separate:
        raise ValueError("The pilot-response check needs a conditional foreground")
    chains, slow_steps, fast_steps = 16, 1, 1 if separate else 4
    seed, burn, retained = 25071986, 256, 4096
    rho, height = 0.35, 1.2
    dt = np.pi / 2 if separate else 1.16
    second = 9 if separate else 6
    shear = 0.21 if separate else 0.0
    root = jnp.eye(27).at[second, 0].set(shear)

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
        b = x[:, second] - rho * a
        gaussian = -0.5 * jnp.sum(x * x, axis=1)
        change = 0.5 * (x[:, second] ** 2 - b**2)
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
        separate_foreground=separate,
    )

    if pilot:
        from .pilot_kicks import fixed_pullback, symmetric

        # Bias the physical response and add a fictitious direction. The
        # endpoint uses the exact sky, including the discontinuous score.
        response = jnp.zeros((6, 1, 3)).at[0, 0, 2].set(0.84).at[1, 0, 2].set(-0.36)
        if linear:
            # Cross-coupling with the current physical position. The
            # resulting proposal field need not be a gradient.
            response = jnp.zeros((7, *response.shape)).at[0].set(response)
            response = response.at[1, 1, 0, 2].set(0.23).at[2, 0, 0, 2].set(-0.14)
        kick = fixed_pullback(decode, score, center=jnp.zeros(6) if linear else None)

        def evaluate(q, metric, _bias, target):
            c = value(q @ metric.T, target)
            return (*kick(q, metric, c, response), c)

        orbit = symmetric(z, evaluate)

    def exact_conditional(current, cache, endpoint, accepted, metric, diagnostic, *, columns):
        # A test-only Gibbs step. The first residual has half-normal
        # magnitude with a sign conditional on the retained active state.
        key, position, _, force, _ = current
        next_key, signs, magnitudes = jax.random.split(cache[0], 3)
        a = position[:, 0]
        same = jax.random.bernoulli(signs, jnp.where(a == 0, 0.5, jax.nn.sigmoid(-height)))
        noise = jax.random.normal(magnitudes, (chains, 27 - second), dtype=position.dtype)
        sign = jnp.where(same == (a >= 0), 1.0, -1.0)
        b = sign * jnp.abs(noise[:, 0])
        residuals = noise.at[:, 0].set(b + (rho - shear) * a)
        pos = position.at[:, second:].set(residuals)
        x = pos @ metric.T
        parts = score(x, value(x, 0.0))
        if pilot:
            force = kick(pos, metric, value(x, 0.0), response)[3]
        return (key, pos, parts.sum(1), force, parts, next_key), {}

    kernel = direct_hmc.block(
        None,
        steps=slow_steps,
        count=burn + retained,
        orbit=orbit,
        after=exact_conditional if separate else None,
    )

    @jax.jit
    def sample(key, state):
        q = (key, state, base.sum(1), state, base)
        if separate:
            q = (*q, jax.random.fold_in(key, 735))
        _, log = kernel(q, dt, root, 0.16, 0.0)
        x = log["z"][burn:] @ root.T
        return x[:, :, (0, second)], log["accepted"][burn:]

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
        hmc_coordinates=9 if separate else 27,
        metric_shear=shear,
        rho=rho,
        height=height,
        force_bias=0.16 if not pilot else 0.0,
        pilot_response=[0.84, -0.36] if pilot else None,
        response_slopes=[[0.0, 0.23], [-0.14, 0.0]] if linear else None,
        accepted=int(accept.sum()),
        transitions=int(accept.size),
        platform=jax.default_backend(),
        moments=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--separate-foreground", action="store_true")
    parser.add_argument("--pilot-kicks", action="store_true")
    parser.add_argument("--linear-response", action="store_true")
    args = parser.parse_args()
    output = args.output
    result = run(
        separate=args.separate_foreground, pilot=args.pilot_kicks, linear=args.linear_response
    )
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
