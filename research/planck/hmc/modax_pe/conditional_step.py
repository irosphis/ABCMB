"""A conditional Plik transition on the actual retained FP64 sky.

The split integrator computes each force afresh. Verlet needs the new
force before its next half kick. Its retained spectral columns give
that force without repeating the integration at the same cosmology.
"""

import jax
import jax.numpy as jnp
from foreground import FIXED, conditional, kernel, refresh_keys


def build(data, names, center, spec, score, count, seed, shift, encode, decode, *, refresh=None):
    """Build the fixed Plik design once, outside the sampler scan."""
    prepare, lo, hi, columns = conditional(data, names, center, spec)
    propose = kernel(prepare, lo, hi, score, count)
    return bind(propose, seed, shift, encode, decode, refresh=refresh), columns


def bind(propose, seed, shift, encode, decode, *, refresh=None):
    """Compose a conditional independence MH move after each physical transition."""

    def after(current, cache, endpoint, accepted, root, diagnostic, *, columns=None):
        key, z, lp, force, parts = current
        previous, iteration, *stored = cache
        if (refresh is None) != (columns is None) or len(stored) != int(columns is not None):
            raise ValueError("Force refresh and cached columns must be requested together")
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
        retained = cube, iteration + 1
        if columns is not None:
            from score import pullback
            from .split_hmc import physical_pullback

            if columns.shape != (6, *cube.shape) or stored[0].shape != columns.shape:
                raise ValueError("Expected six tangent columns per retained sky")
            jac = jnp.where(accepted[None, :, None, None], columns, stored[0])
            retained = (*retained, jac)

            def recompute():
                rows, _, backward = physical_pullback(final_z, root, lambda q: decode(q + shift))
                scored, gx, gc = refresh(rows, cube)
                new_force = backward(pullback(gx, gc, jac))
                ok = jnp.all(jnp.abs(scored - final_parts) < 1e-8, axis=1)
                return jnp.where(take[:, None], new_force, force), ok

            force, consistent = jax.lax.cond(
                diagnostic, lambda: (force, jnp.ones_like(take)), recompute
            )
            extra.update(fg_force=force, fg_valid=valid & consistent)
        return (key, final_z, final_lp, force, final_parts, *retained), extra

    return after
