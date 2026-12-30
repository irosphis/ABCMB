"""Contract one primal and up to six explicit tangents in one Wigner pass."""

import jax
import jax.numpy as jnp

from . import angular_blocks as ab


def factor_partials(s, g):
    """Stack the fourteen coefficients and two local partials in the tile."""
    a, linear = jax.linearize(ab.factors, s, g)
    z, o = jnp.zeros_like(s), jnp.ones_like(s)
    return jnp.concatenate((a, linear(o, z), linear(z, o)), axis=1)


def contractions(launch, table, mult, powers, variance, shear):
    """Add the two scalar deflection contributions to all power derivatives."""
    count, fields, nl = powers.shape
    if (
        not 2 <= count <= 7
        or fields != 3
        or variance.shape != (count, table.shape[0], table.shape[-1])
        or shear.shape != variance.shape
    ):
        raise ValueError("Expected one to six power tangents with matching deflections")
    factors = factor_partials(variance[0], shear[0])
    rows = launch(table, mult, powers.reshape(-1, nl), factors)
    # Collapse intervals before applying the two local responses at each angle.
    parts = rows.sum(axis=1).transpose(1, 0, 2).reshape(count + 2, 4, *variance.shape[1:])
    rs, rg = parts[-2:]
    direct = parts[1:count]
    dots = direct + rs * variance[1:, None] + rg * shear[1:, None]
    return jnp.concatenate((parts[:1], dots), axis=0)


def apply(geom, raw, pp, nout, launch):
    """Input arrays have a leading (value, direction...) axis, shared geometry."""
    if raw.ndim != 3 or pp.ndim != 2 or len(pp) != len(raw):
        raise ValueError("Unmatched angular columns")
    ab.check(geom, raw[0], pp[0], nout)
    table, weights, reference = jax.lax.stop_gradient(geom)
    ell = jnp.arange(2, pp.shape[1] + 2, dtype=pp.dtype)
    factor = (2 * ell + 1) / (4 * jnp.pi)
    deflection = factor * (ell * (ell + 1)) * pp
    s, g = jax.vmap(lambda v: ab.moments(table, reference, v))(deflection)
    xi = contractions(launch, table, ab.multipoles(ell), raw * factor, s, g)

    def inverse(real):
        t, x, p, m = 2 * jnp.pi * ab.integrate(table, weights, real, nout)
        return jnp.stack((t, (p + m) / 2, (p - m) / 2, x))

    return jax.vmap(inverse)(xi)
