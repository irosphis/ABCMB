"""Shared radial operators on a rescaled ABCMB distance grid.

The operator uses a fixed fiducial grid. Applications include selected
unlensed multipoles and the full grid required for ABCMB lensing.
"""

import jax
import jax.numpy as jnp

from abcmb.utils import bessel


def weights(nodes, targets, order=6):
    """Local Lagrange interpolation on ascending nodes with boundary stencils."""
    if order < 2 or nodes.size < order:
        raise ValueError("Insufficient interpolation nodes")
    left = jnp.searchsorted(nodes, targets, side="right") - order // 2
    idx = jnp.clip(left, 0, nodes.size - order)[:, None] + jnp.arange(order)
    x = nodes[idx]
    diag = jnp.eye(order, dtype=bool)
    num = jnp.where(diag, 1., targets[:, None, None] - x[:, None, :])
    den = jnp.where(diag, 1., x[:, :, None] - x[:, None, :])
    return idx, jnp.prod(num / den, axis=-1)


def interpolate(values, nodes, targets):
    """Interpolate the last axis without materializing a full stencil tensor."""
    idx, coeff = weights(nodes, targets)
    return sum(values[..., idx[:, i]] * coeff[:, i] for i in range(idx.shape[1]))


def deposit(fields, chi, w, ref):
    """Transfer the physical quadrature weights with the transpose stencil.

    For smooth radial functions, interpolating the kernel to each physical
    distance and transposing the stencil preserves the native source weights.
    Use only on long waves where the radial phase is adequately sampled.
    """
    idx, coeff = weights(-ref, -chi)
    weighted = fields * w
    out = jnp.zeros((*fields.shape[:-1], len(ref)), dtype=fields.dtype)
    for i in range(idx.shape[1]):
        out = out.at[..., idx[:, i]].add(weighted * coeff[:, i])
    return out


def transform(channels, chi, k, reference, measure, physical_weights=None, low=0, taper=False):
    """Change variables to the reference distance and reciprocal wave number.

    Anchor the beginning of the time integral at the same fiducial node.
    Endpoint stencils extrapolate a short distance. This policy is tested
    only for the two nearby inputs recorded with this prototype.
    """
    s = chi[0] / reference[0]
    if low and (physical_weights is None or not 0 < low <= len(k)):
        raise ValueError("Transposed interpolation needs native weights and a valid split")
    if taper:
        if low < 2:
            raise ValueError("Tapering needs at least two long waves")
        # Gradually restore the native wave numbers where the radial functions
        # are smooth enough for the transposed distance rule. The trapezoid
        # integrates on the actual transformed nodes and includes their spacing.
        t = jnp.clip(2 * k[:low] / k[low - 1] - 1., 0., 1.)
        local = 1. + (s - 1.) * t**3 * (10. - 15. * t + 6. * t**2)
        q = jnp.concatenate((k[:low] / local, k[low:] / s))
    else:
        q = k / s
    shifted = interpolate(channels, k, q)
    modes = jnp.swapaxes(shifted, 1, 2)
    source = interpolate(modes[:, low:], -chi, -s * reference) * (s * measure)
    if low:
        if taper:
            def scatter(f, scale):
                return deposit(f, chi / scale, physical_weights, reference)
            long_waves = jax.vmap(scatter, in_axes=(1, 0), out_axes=1)(modes[:, :low], local)
        else:
            long_waves = deposit(modes[:, :low], chi / s, physical_weights, reference)
        source = jnp.concatenate((long_waves, source), axis=1)
    return source, q


def radial_grid(indices, k, distance):
    """Evaluate ABCMB's four radial functions once for all cosmologies."""
    x = k[:, None] * distance[None, :]

    def basis(idx):
        ell, phi = bessel.phi_all(idx)
        phi0, phi1, phi2 = phi(x)
        l = ell.astype(x.dtype)
        eps = jnp.sqrt(3. / 8. * (l + 2.) * (l + 1.) * l * (l - 1.))
        return jnp.stack((phi0, phi1, phi2, phi0 * eps / x**2))

    return jax.vmap(basis)(indices)


def contract(table, source, k, amp, tilt, pivot):
    """Contract the same table with a batch of sources and integrate over k."""
    contributions = jnp.einsum("lckt,bckt->bclk", table, source,
                               precision=jax.lax.Precision.HIGHEST)
    t = contributions[:, :3].sum(axis=1)
    e = contributions[:, 3]
    power = 4 * jnp.pi * amp[:, None] * (k / pivot)**(tilt[:, None] - 1.) / k
    integrand = jnp.stack((t*t, t*e, e*e), axis=1) * power[:, None, None, :]
    return jnp.trapezoid(integrand, k[:, None, None, :], axis=-1)
