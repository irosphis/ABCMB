"""Symmetrized conditional means from the existing supported Plik foreground pool."""

import jax.numpy as jnp

from .multiple_try import weight


def average(old, candidates, valid):
    """Include the pre-foreground state exactly once, even if no proposal is supported.

    Use the 18 physical amplitudes for the pinned Plik model. The conditional
    target-to-proposal ratio must be proportional to multiple_try.weight.
    No likelihood or random draw is needed. The output is a mean estimator.
    Keep the original accept/reject decision to drive the chain.
    """
    if old.shape[-1] != 18 or candidates.shape != (*old.shape[:-1], valid.shape[-1], 18):
        raise ValueError("Use the same 18 foreground amplitudes at each candidate slot")
    if valid.shape != candidates.shape[:-1] or valid.dtype != jnp.bool_:
        raise ValueError("Provide one support flag per proposal")
    safe = jnp.where(valid[..., None], candidates, old[..., None, :])
    masses = jnp.where(valid, weight(safe), 0.0)
    change = jnp.sum(masses[..., None] * (safe - old[..., None, :]), axis=-2)
    return old + change / (weight(old) + masses.sum(-1))[..., None]
