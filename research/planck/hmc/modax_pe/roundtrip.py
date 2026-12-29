"""Reverse raw HMC proposals with the same executable and freshly evaluated forces."""

import time

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.mcmc.integrators import IntegratorState

from .measure import save


def instrument(scan, state, count):
    """Prepare inactive overrides. Only the separate diagnostic run enables them."""
    _, z, value, force, parts = state[:5]
    blank = (jnp.asarray(False), IntegratorState(z, z, value, force), parts)

    def call(carry, dt, root, *context):
        return scan(carry, dt, root, *context[:-1], launches=context[-1])

    return call, jax.tree.map(lambda a: jnp.zeros((count, *a.shape), a.dtype), blank)


def reverse(trace):
    """Start at every unfiltered endpoint, with the raw momentum negated."""
    parts = trace["parts"][:, -1]
    initial = IntegratorState(
        trace["position"][:, -1],
        -trace["p1"],
        jnp.sum(parts, axis=-1) + trace["ld"][:, -1],
        trace["force"][:, -1],
    )
    return jnp.ones(len(parts), dtype=bool), initial, parts


def compare(initial, forward, backward):
    """Measure every drift against its forward partner, in whitened coordinates."""
    _, z, _, _, terms = initial[:5]
    entry = np.concatenate((np.asarray(z)[None], np.asarray(forward["z"][:-1])))
    old = np.concatenate((np.asarray(terms)[None], np.asarray(forward["retained"][:-1])))

    def flipped(key, start):
        return np.concatenate((np.asarray(forward[key])[:, -2::-1], start[:, None]), axis=1)

    np.testing.assert_array_equal(backward["p0"], -np.asarray(forward["p1"]))
    score = np.asarray(backward["parts"]) - flipped("parts", old)
    err = np.asarray(backward["position"]) - flipped("position", entry)
    dp = np.asarray(backward["p1"]) + np.asarray(forward["p0"])
    ratio = np.asarray(backward["delta"]) + np.asarray(forward["delta"])
    return dict(
        paths=int(np.size(ratio)),
        rejected=int(np.count_nonzero(~np.asarray(forward["accepted"]))),
        max_position=float(abs(err[:, -1]).max()),
        max_orbit=float(abs(err).max()),
        max_momentum=float(abs(dp).max()),
        max_component=float(abs(score).max()),
        lowE_mismatches=int(np.count_nonzero(abs(score[..., 2]) > 1.0e-9)),
        max_log_ratio=float(abs(ratio).max()),
    )


def audit(out, runner, before, dt, context, forward, *, first_sky=False):
    """Use the compiled block again after the production timer and discard its carry."""
    t = time.time()
    _, trace = runner(before, dt, *context[:-1], reverse(forward))
    jax.block_until_ready(trace)
    stop = time.time()
    if first_sky:
        save(out, "backward_sky", **{k: trace[k][0] for k in ("trial", "parts", "c")})
        save(out, "reverse", **{k: v for k, v in trace.items() if k != "c"})
    else:
        save(out, "reverse", **trace)
    result = compare(before, forward, trace)
    print("Reverse block", result, flush=True)
    return dict(start=t, end=stop, **result)
