"""Separate multipole and angular factors in the full FP64 lensing map."""

import jax
import jax.numpy as jnp

from .angular import CorrectionGeometry, _response


def multipoles(ell):
    """Twelve multipole-only weights. Input starts at ell=2."""
    p = ell * (ell + 1.0) / 4.0
    r = p - 1.0
    a, b = p - 0.5, p - 1.5
    u, v = p * a, (p - 3.0) * b
    return jnp.stack(
        (
            2 * p,
            p * p,
            u,
            r * r,
            2 * jnp.sqrt(a * b),
            jnp.sqrt(u * v),
            a,
            b,
            0.5 * v,
            jnp.sqrt(u),
            jnp.sqrt(p * b),
            0.5 * (2 * r * p + u),
        ),
        axis=-1,
    )


def factors(s, g):
    """The cost of these functions scales with the number of angular nodes."""
    if g.shape != s.shape or g.ndim < 1:
        raise ValueError("Require one variance and shear per separation")
    e = jnp.exp(s)
    b = g * g
    return jnp.stack(
        (
            s,
            g,
            b,
            e,
            b * e,
            e * e,
            b * e * e,
            g * jnp.exp((7 / 3) * s),
            b * jnp.exp(3 * s),
            g * jnp.exp((4 / 3) * s),
            g * jnp.exp((10 / 3) * s),
            b * jnp.exp(5 * s),
            g * jnp.exp((2 / 3) * s),
            g * jnp.exp((5 / 3) * s),
        ),
        axis=-2,
    )


def kernels(d, multipole, angle):
    """Common multipole attenuation and four real-space lensing kernels."""
    d00, d11, dm, d22, d2m, d20, d31, d3m1, d3m3, d40, d4m2, d4m4 = d
    twice, p2, u, r2, ab, w, a, b, v2, pa, pb, rp = multipole.T[:, :, None]
    s, g, gg, e, gg1, e2, gg2, g73, gg3, g43, g103, gg5, g23, g53 = angle
    atten = jnp.exp(-twice * s)
    common = e2 + r2 * gg2
    conv = w * gg3
    uu = u * gg1
    t = d00 * (1.0 + p2 * gg) + dm * (twice * g) + d2m * uu
    plus = d22 * common + d31 * (ab * g73) + d40 * conv
    minus = d2m * common + dm * (a * g43) + d3m3 * (b * g103) + 0.5 * d00 * uu + d4m4 * (v2 * gg5)
    cross = d20 * (e + rp * gg1) + d11 * (pa * g23) + d3m1 * (pb * g53) + 0.5 * d4m2 * conv
    return atten, (t, plus, minus, cross)


def correlations(powers, s, g, fixed, *, panel=False):
    d, multipole = fixed
    atten, basis = kernels(d, multipole, factors(s, g))
    match = (0, 2, 2, 1)

    def apply(i, kernel):
        if panel:
            return jnp.dot(powers[i][:, 0], atten * kernel, precision="highest")
        return jnp.sum(powers[i] * atten * kernel, axis=0)

    return tuple(apply(i, f) for i, f in zip(match, basis, strict=True))


def moments(table, reference, deflection):
    """Two linear maps for every separation in one batched contraction."""
    # Combine tile and family axes inside dot_general. Leave the final
    # separation dimension contiguous in the multipole table.
    z = jnp.einsum("l,tflw->ftw", deflection, table[:, 1:3], precision="highest")
    return jnp.dot(deflection, reference, precision="highest") - z[0], z[1]


def integrate(table, weights, values, nout):
    """One inverse transform per family, retaining the quadrature over all nodes."""

    def apply(index, x):
        return jnp.einsum("tlw,tw->l", table[:, index, :nout, :], weights * x, precision="highest")

    xi, plus, minus, cross = values
    return jnp.stack([apply(0, xi), apply(5, cross), apply(3, plus), apply(4, minus)])


def check(geom, raw, pp, nout, *, residual=False):
    table, weights, ref = geom
    if (
        isinstance(geom, CorrectionGeometry) != residual
        or pp.ndim != 1
        or raw.shape != (3, len(pp))
        or not 0 < nout <= len(pp)
        or table.shape != (weights.shape[0], 12, len(pp), weights.shape[1])
        or ref.shape != pp.shape
        or any(x.dtype != jnp.float64 for x in (*geom, raw, pp))
    ):
        raise ValueError("Require full, double-precision Wigner and power arrays")


def correlate(geom, raw, pp, nout, *, separate=False, response=False, kernel=None):
    """A single sky on the native Wigner grid. Batch with vmap over cosmologies."""
    residual = getattr(kernel, "residual", False)
    check(geom, raw, pp, nout, residual=residual)
    if kernel is not None and not separate:
        raise ValueError("An external kernel requires both whole-grid angular transforms")
    table, weights, reference = jax.lax.stop_gradient(geom)
    ell = jnp.arange(2, len(pp) + 2, dtype=pp.dtype)
    mult = multipoles(ell)
    factor = (2 * ell + 1) / (4 * jnp.pi)
    deflection = factor * (ell * (ell + 1)) * pp
    powers = raw * factor

    def evaluate(d, s, g):
        args = (tuple(powers[:, :, None]), s, g, (d, mult))
        if response:
            return _response(correlations, *args)
        return correlations(*args)

    if separate:
        s, g = moments(table, reference, deflection)
        if kernel is None:
            result = jax.lax.map(lambda args: evaluate(*args), (table, s, g))
        else:
            result = kernel(table, mult, powers, s, g)
        summed = integrate(table, weights, result, nout)
    else:
        c0 = deflection @ reference

        def one(args):
            d, w = args
            sigma = c0 - deflection @ d[1]
            g = deflection @ d[2]
            t, plus, minus, cross = evaluate(d, sigma, g)

            def back(i, f):
                return d[i, :nout] @ (f * w)

            return jnp.stack((back(0, t), back(5, cross), back(3, plus), back(4, minus)))

        summed = jnp.sum(jax.lax.map(one, (table, weights)), axis=0)
    t, x, p, m = 2 * jnp.pi * summed
    if residual:
        t, x = t + raw[0, :nout], x + raw[1, :nout]
        return t, x, (p + m) / 2 + raw[2, :nout], pp[:nout], (p - m) / 2
    return t, x, (p + m) / 2, pp[:nout], (p - m) / 2
