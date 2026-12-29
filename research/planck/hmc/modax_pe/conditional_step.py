"""A conditional Plik transition on the actual retained FP64 sky.

This hook only supports the split integrator. Its next kick recomputes
a physical force, so a changed foreground amplitude cannot invalidate
a cached start gradient. The Gaussian proposal and the full likelihood
are the same ones used by the existing conditional foreground kernel.
"""

import jax
import jax.numpy as jnp
from foreground import FIXED, conditional, kernel, refresh_keys


def build(data, names, center, spec, score, count, seed, shift, encode, decode):
    """Build the fixed Plik design once, outside the sampler scan."""
    prepare, lo, hi, columns = conditional(data, names, center, spec)
    propose = kernel(prepare, lo, hi, score, count)
    return bind(propose, seed, shift, encode, decode), columns


def bind(propose, seed, shift, encode, decode):
    """Compose a conditional independence MH move after each physical transition."""

    def after(current, cache, endpoint, accepted, root, diagnostic):
        key, z, lp, force, parts = current
        previous, iteration = cache
        if z.shape != shift.shape or root.shape != (z.shape[1],) * 2:
            raise ValueError("Invalid triangular foreground metric or shift")
        if endpoint.shape != previous.shape or endpoint.shape[0] != len(z):
            raise ValueError("Missing retained spectra for the previous physical states")

        # On HMC rejection the old sky remains current. Only an accepted
        # physical endpoint may replace its chain's retained spectrum.
        cube = jnp.where(accepted[:, None, None], endpoint, previous)
        x, ld = decode(z @ root.T + shift)[:2]

        def update():
            keys = refresh_keys(seed, iteration, len(z))
            y, trial, take, delta, ratio, number, valid = propose(keys, x, cube, parts)
            # Since the upper-right block is exactly zero, solve only
            # for the new nuisance coordinates. Each chain has its own shift.
            rhs = encode(y, jnp)[:, FIXED:] - shift[:, FIXED:]
            rhs -= z[:, :FIXED] @ root[FIXED:, :FIXED].T
            tail = jax.scipy.linalg.solve_triangular(root[FIXED:, FIXED:], rhs.T, lower=True)
            candidate = z.at[:, FIXED:].set(tail.T)
            candidate = jnp.where((number > 0)[:, None], candidate, z)
            roundtrip, proposed_ld = decode(candidate @ root.T + shift)[:2]
            valid &= jnp.all(root[:FIXED, FIXED:] == 0)
            valid &= jnp.all(roundtrip[:, :FIXED] == x[:, :FIXED], axis=1)
            valid &= jnp.all(jnp.abs(roundtrip - y) < 1e-10, axis=1)
            valid &= jnp.all(jnp.abs(trial[:, 1:3] - parts[:, 1:3]) < 1e-8, axis=1)
            # This ratio is in physical amplitude space. The transformed
            # density below includes the Jacobian for the NEXT HMC move.
            return (
                y,
                trial,
                take,
                delta,
                ratio,
                number.astype(jnp.int32),
                valid,
                candidate,
                proposed_ld,
            )

        def skip():
            # Reverse launches test the raw HMC orbit only.
            flag = jnp.zeros_like(accepted)
            zero = jnp.zeros_like(lp)
            return x, parts, flag, zero, zero, zero.astype(jnp.int32), ~flag, z, ld

        y, trial, take, delta, ratio, number, valid, candidate, new_ld = jax.lax.cond(
            diagnostic, skip, update
        )
        final_z = jnp.where(take[:, None], candidate, z)
        final_parts = jnp.where(take[:, None], trial, parts)
        final_lp = jnp.where(take, trial.sum(-1) + new_ld, lp)
        extra = dict(
            fg_y=y,
            fg_z=candidate,
            fg_raw=trial,
            fg_ld=new_ld,
            fg_accept=take,
            fg_delta=delta,
            fg_ratio=ratio,
            fg_count=number,
            fg_valid=valid,
        )
        return (key, final_z, final_lp, force, final_parts, cube, iteration + 1), extra

    return after
