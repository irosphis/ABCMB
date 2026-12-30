"""Check a packed radial call against explicit differentiation of the unfactored quadrature."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .long_waves import blue, integral, nodes
from .operator_table import transform
from .shared_sky import Schedule, refine, shift_time, transfers


@pytest.mark.parametrize("scale", [1.0, 0.997, 1.004])
def test_jvp_commutes_with_projection(scale):
    rng = np.random.default_rng(321)
    nc, nb, nf, nk, nt, nl = 4, 2, 24, 5, 11, 8
    k = jnp.geomspace(0.001, 0.2, nf)
    matrix = jnp.asarray(rng.normal(size=(nf, nk)))
    fields = jnp.asarray(rng.normal(size=(nb, 4, nt, nk)))
    table = jnp.asarray(rng.normal(size=(nf, nl, 3, nt)))
    ell = jnp.arange(2.0, nl + 2)
    norm = jnp.sqrt(3.0 / 8.0 * (ell + 2.0) * (ell + 1.0) * ell * (ell - 1.0))
    ref = jnp.linspace(101.0, 4.0, nt)
    measure = jnp.linspace(0.3, 0.9, nt)
    chi = ref[None] * jnp.array([scale, scale - 0.002])[:, None] + 0.02 * jnp.sin(jnp.arange(nt))
    dc = jnp.asarray(rng.normal(size=(nc, nb, nt)))
    df = jnp.asarray(rng.normal(size=(nc, *fields.shape)))

    def explicit(row, radii):
        a, b, c, p = row @ matrix.T
        values = jnp.stack([a + b / k**2, c * k, p * 1.27, p * jnp.sqrt(6.0)])
        s, q = transform(values, radii, k, ref, measure)
        t = jnp.einsum("flct,cft->lf", table, s[:3])
        e = norm[:, None] * jnp.einsum(
            "flt,ft->lf", table[:, :, 0], s[3] / (k[:, None] * ref[None, :]) ** 2
        )
        return jnp.stack((t, e))

    def packed(row, radii):
        return shift_time(row, radii, ref, measure, Schedule(tile=8))

    def with_dots(fn):
        return jax.vmap(
            lambda a, b: jax.jvp(jax.vmap(fn), (fields, chi), (a, b)), out_axes=(None, 0)
        )(df, dc)

    native, dnative = with_dots(explicit)
    (f, s), (dfine, ds) = with_dots(packed)
    full = refine(k, matrix, k, jnp.concatenate((f[None], dfine)), s, ds, 6)
    result = transfers(table, full, 1.27, norm, k, ref)
    np.testing.assert_allclose(result[0], native, rtol=3.0e-11, atol=2.0e-9)
    np.testing.assert_allclose(result[1:], dnative, rtol=3.0e-10, atol=2.0e-8)
    primal = refine(k, matrix, k, f[None], s, None, 6)
    np.testing.assert_allclose(full[0], primal[0], rtol=3.0e-14, atol=1.0e-14)


def test_out_of_range_distance_is_invalid():
    a = jnp.ones((4, 10, 5))
    r = jnp.linspace(120.0, 1.0, 10)
    for bad in (r * 1.08, r[::-1], r.at[-1].set(0.0)):
        fields, scale = shift_time(a, bad, r, jnp.ones_like(r), Schedule())
        assert np.isnan(scale) and not np.isfinite(fields).all()
    with pytest.raises(ValueError):
        Schedule(margin=0)


def test_physical_wave_partition():
    from types import SimpleNamespace

    transfer = jnp.asarray(np.random.default_rng(191).normal(size=(2, 9, 160)))
    k = jnp.geomspace(0.00001, 0.5, 160)
    edge = k[70]
    p = dict(A_s=2.0e-9, n_s=0.961)
    ss = SimpleNamespace(k_axis_transfer=k, k_pivot=0.05)
    full = integral(transfer, k, 0.05, p, jnp.ones_like(k))
    combined = nodes(ss, transfer, transfer[:, :, :71], 1.0, p)
    np.testing.assert_allclose(combined, full, rtol=1.0e-12, atol=1.0e-21)
    for point, value in ((edge / 2, 0.0), (edge, 1.0)):
        w, dw = jax.value_and_grad(lambda q: blue(q, edge))(point)
        assert w == value and abs(dw) < 1.0e-11

    # Both weight arguments move with physical k. Differentiate a nontrivial dilation.
    def rescaled(s):
        return nodes(ss, transfer, transfer[:, :, :71], s, p)

    x = 1.003
    fd = (rescaled(x + 1.0e-6) - rescaled(x - 1.0e-6)) / (2.0e-6)
    np.testing.assert_allclose(fd, jax.jacfwd(rescaled)(x), rtol=1.0e-6, atol=1.0e-14)


def test_sweep_requires_the_tiled_moment_layout():
    from .shared_sky import projector

    for bounded, moments in [(True, False), (False, True), (False, False)]:
        opts = Schedule(bounded=bounded, limber_moments=moments)
        with pytest.raises(ValueError, match="bounded Limber"):
            projector(None, (), opts, sweep=object())
