"""Public modax.Block check with the ABCMB massive neutrino Friedmann equation."""

import math

import jax
import jax.numpy as jnp
import modax
import numpy as np
from modax.device import cuda

Q = (0.583165, 2.0, 4.0, 7.26582, 13.0)
W = (0.0081201, 0.689407, 2.8063, 2.05156, 0.12681)
V = tuple(w * (1.0 + math.exp(-q)) / q**2 for w, q in zip(W, Q, strict=True))
START = -16.1


@cuda.jit(device=True)
def inverse_hubble(t, p):
    a = math.exp(t)
    x = (a * p[4]) * (a * p[4])
    integral = (
        V[0] * math.sqrt(Q[0] * Q[0] + x)
        + V[1] * math.sqrt(Q[1] * Q[1] + x)
        + V[2] * math.sqrt(Q[2] * Q[2] + x)
        + V[3] * math.sqrt(Q[3] * Q[3] + x)
        + V[4] * math.sqrt(Q[4] * Q[4] + x)
    )
    return a / math.sqrt(p[0] + a * p[1] + a * a * a * a * p[2] + p[3] * integral)


def conformal(y, t, p):
    return (inverse_hubble(t, p),)


def publish(y, t, p):
    g = inverse_hubble(t, p)
    if p[6] > 0.5:
        return math.log(y[0]), math.log(g)
    return y[0], g


def stream(y, t, p, u):
    # A free-streaming Fourier phase and log of the homogeneous UFA decay.
    tau = math.exp(u[0]) if p[6] > 0.5 else u[0]
    g = math.exp(u[1]) if p[6] > 0.5 else u[1]
    w = p[7] * g
    return -w * y[1], w * y[0], -3.0 * g / tau


def graph(waves, outputs=2, rate=64, stats=False, rtol=1.0e-11):
    """One Friedmann solve per cosmology with independent physical test modes."""
    nodes = np.linspace(START, 0.0, math.ceil(-START * rate) + 1)[1:-1]
    background = modax.Block(
        conformal,
        method=modax.Tsit5(),
        save_hook=publish,
        max_nodes=nodes.size + 1024,
        node_times=nodes,
    )
    mode = modax.Block(stream, method=modax.Tsit5(), reads=background)
    save = jnp.linspace(START, 0.0, outputs)
    ks = jnp.asarray(waves)[:, None, None]

    def run(parameters, logarithmic):
        batch = parameters.shape[0]
        parameters = jnp.concatenate((parameters, jnp.full((batch, 1), logarithmic)), axis=1)
        y = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0]), (len(waves), batch, 3))
        return modax.solve(
            [background, mode],
            (parameters[:, 5:6], y),
            save,
            (parameters, ks),
            rtol=rtol,
            atol=rtol * 0.01,
            first_step=0.001,
            max_steps=4096,
            sens_error_control=False,
            return_stats=stats,
        )

    return run


def quadrature(parameters):
    """Independent 128-node Gauss-Legendre integration in log a."""
    x, weights = np.polynomial.legendre.leggauss(128)
    a = jnp.asarray(np.exp(START * (1.0 - x) * 0.5))

    def one(p):
        e = (a * p[4]) ** 2
        integral = sum(w * jnp.sqrt(q * q + e) for q, w in zip(Q, V, strict=True))
        d = a / jnp.sqrt(p[0] + a * p[1] + a**4 * p[2] + p[3] * integral)
        return p[5] - 0.5 * START * jnp.dot(jnp.asarray(weights), d)

    return jax.vmap(one)(parameters)
