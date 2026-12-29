"""Use the spherical Bessel equation and share the quadrupole moment with E."""

import jax.numpy as jnp


def transfers(radial, fields, scale_pol, normal, ell, k, chi, *, out_dtype=None):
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
    dtype = fields.dtype if out_dtype is None else out_dtype
    # The polarization in T may be switched off. Preserve the E moment
    # without dividing by that scale. Work on all derivative columns too.
    if out_dtype is None:
        weight = scale_pol * p
        plain = jnp.concatenate((a + v - weight, p / (x * x)), axis=1).astype(radial.dtype)
        derivative = (c - 3.0 * weight / x).astype(radial.dtype)
    else:
        if radial.dtype != jnp.float32 or fields.dtype != radial.dtype:
            raise ValueError("Narrow wave buffers require FP32 inputs and radial tables")
        # Round only the small geometric arrays. Do not widen any large
        # field between the wave product and its time contraction.
        amp = jnp.asarray(scale_pol, fields.dtype)
        inv2 = (1.0 / (x * x)).astype(fields.dtype)
        inv1 = (3.0 * scale_pol / x).astype(fields.dtype)
        plain = jnp.concatenate((a + v - amp * p, p * inv2), axis=1)
        derivative = c - p * inv1
    products = jnp.einsum("flt,fct->flc", radial[:, :, 0], plain, precision="highest")
    offset, moment = jnp.split(products.astype(dtype), 2, axis=-1)
    flow = jnp.einsum("flt,fct->flc", radial[:, :, 1], derivative, precision="highest")
    q = 1.5 * ell[:nl] * (ell[:nl] + 1) * scale_pol
    temp = offset + flow.astype(dtype) + q[None, :, None] * moment
    pol = (jnp.sqrt(6.0) * normal[:nl])[None, :, None] * moment
    return jnp.stack((temp, pol), axis=0).transpose(3, 0, 2, 1).reshape(cols, b, 2, nl, nk)
