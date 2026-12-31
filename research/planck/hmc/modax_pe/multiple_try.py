"""Independent multiple-try Metropolis with a single fresh foreground score."""

import jax
import jax.numpy as jnp
from foreground import candidates


def pick_uniform(key):
    # Separate domain from split(key, 2) used by Gaussian and MH draws.
    return jax.random.uniform(jax.random.fold_in(key, 0x4D545259), (), jnp.float64)


def weight(row):
    return 1.0 / jnp.sqrt(row[..., 0] * row[..., 2])


def choose(old, values, support, pick):
    """Select one physical candidate and keep the reverse pool excluding it."""
    safe = jnp.where(support[:, None], values, old)
    weights = jnp.where(support, weight(safe), 0.0)
    prefix = jnp.cumsum(weights)
    u = jnp.minimum(pick * prefix[-1], jnp.nextafter(prefix[-1], 0.0))
    index = jnp.argmax(support & (prefix > u))
    # The empty pool selects the current state with a zero correction.
    # Exclude the winner by index, avoiding cancellation if it dominates.
    y = safe[index]
    i = jnp.arange(len(support))
    mass = jnp.sum(jnp.where(i != index, weights, 0))
    left = jnp.sum(jnp.where(i < index, weights, 0))
    balance = jnp.log1p(mass / weight(y)) - jnp.log1p(mass / weight(old))
    return y, support.sum(), balance, jnp.stack((mass, left))


def select(key, draw_key, old, mean, chol, lo, hi, count, *, record_means=False):
    values, valid = candidates(draw_key, mean, chol, lo, hi, count)
    proposal = choose(old, values, valid, pick_uniform(key))
    if not record_means:
        return proposal

    from .foreground_pool import average

    # Reuse both the support mask and the draws without touching the MH keys.
    y, number, balance, audit = proposal
    return y, number, balance, jnp.concatenate((audit, average(old, values, valid)))
