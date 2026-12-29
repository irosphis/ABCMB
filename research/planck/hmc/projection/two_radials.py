"""Use the spherical Bessel equation and share the quadrupole moment with E."""

import jax.numpy as jnp


def transfers(radial, fields, scale_pol, normal, ell, k, chi):
    """Accumulate T and E from j and j' with two matrix products.

    For exact radial functions phi2 = (1.5*l*(l+1)/x**2 - 1)*j - 3*j'/x.
    This identity need not hold exactly for independently interpolated
    ABCMB tables, hence the opt-in selection in the shared operator.
    """
    cols, b, nf, nk, nt = fields.shape
    nl = radial.shape[1]
    if nf != 4 or radial.shape != (nk, nl, 2, nt) or (len(k), len(chi)) != (nk, nt):
        raise ValueError("Expected two radial families on the shared positive grid")
    a, v, c, p = fields.transpose(2, 3, 0, 1, 4).reshape(4, nk, cols * b, nt)
    x = (k[:, None] * chi[None, :])[:, None, :]
    # The polarization in T may be switched off. Preserve the E moment
    # without dividing by that scale. Work on all derivative columns too.
    weight = scale_pol * p
    plain = jnp.concatenate((a + v - weight, p / (x * x)), axis=1).astype(radial.dtype)
    derivative = (c - 3.0 * weight / x).astype(radial.dtype)
    products = jnp.einsum("flt,fct->flc", radial[:, :, 0], plain, precision="highest")
    offset, moment = jnp.split(products.astype(fields.dtype), 2, axis=-1)
    flow = jnp.einsum("flt,fct->flc", radial[:, :, 1], derivative, precision="highest")
    q = 1.5 * ell[:nl] * (ell[:nl] + 1) * scale_pol
    temp = offset + flow.astype(fields.dtype) + q[None, :, None] * moment
    pol = (jnp.sqrt(6.0) * normal[:nl])[None, :, None] * moment
    return jnp.stack((temp, pol), axis=0).transpose(3, 0, 2, 1).reshape(cols, b, 2, nl, nk)
