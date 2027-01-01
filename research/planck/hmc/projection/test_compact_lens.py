"""Invariant and differentiation checks for the optional lens endpoint."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import compact_lens as lens
from .compact_projector import density_on_rays, metadata

jax.config.update("jax_enable_x64", True)


def test_geometry_and_interpolation():
    info = metadata()
    assert len(info["potential_knots"]) == 38 and info["angles"] == 276
    k = lens.knots()
    m = lens.matrix(k, lens.LMAX)
    np.testing.assert_array_equal(m[k - 2], np.eye(len(k)))
    ell = np.arange(2, lens.LMAX + 1, dtype=float)

    def test_profile(x):
        return (2 + np.log(x)) / (x * (1.0 + x)) ** 2

    np.testing.assert_allclose(m @ test_profile(k), test_profile(ell), rtol=2e-15, atol=0)
    with pytest.raises(ValueError):
        lens.matrix(k[:-1], lens.LMAX)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_zero_potential_and_direction(dtype):
    g = lens.build(top=36, count=9, dtype=dtype)
    raw = jnp.asarray(np.random.default_rng(70).normal(size=(2, 3, 35)) * 1e-10)
    zeros = jnp.zeros((2, len(g.nodes)))
    nout = 23

    def run(r, p):
        return lens.spectra(g, r, lens.interpolate(g, p), nout)

    call = jax.jit(run)
    v = call(raw, zeros)
    assert v.shape == (2, 4, nout + 2)
    np.testing.assert_array_equal(v[:, :, :2], 0)
    np.testing.assert_array_equal(v[:, 2], 0)
    np.testing.assert_allclose(v[:, (0, 3, 1), 2:], raw[:, :, :nout] * (2.7255e6) ** 2, rtol=2e-15)
    phi = jnp.ones_like(zeros) * 1e-4 / (g.nodes * (g.nodes + 1)) ** 2
    step = 0.002 if dtype == jnp.float32 else 1e-5
    tangent = jax.jvp(lambda u: call(raw, u), (phi,), (phi,))[1]
    fd = (call(raw, phi * (1 + step)) - call(raw, phi * (1 - step))) / (2 * step)
    assert jnp.isfinite(tangent).all()
    assert float(jnp.linalg.norm(tangent - fd) / jnp.linalg.norm(fd)) < (
        0.001 if dtype == jnp.float32 else 2e-8
    )


def test_local_limber_boundaries_and_tangents():
    k = jnp.array([0.01, 0.024, 0.036, 0.067, 0.088, 0.12, 0.24, 0.5])
    n = 6

    def profile(x):
        v = jnp.log(x) + 3
        return 5 + v + v**2 + v**3

    d = profile(k) * k**2
    d = d.at[n:].set(d[n - 1] * (k[n:] / k[n - 1]) ** 1.25)
    q = jnp.array([[0.002, 0.01, 0.017, 0.037, 0.101, 0.12, 0.143, 0.39, 0.7]])

    def apply(r):
        return density_on_rays(k, d[None, :], r, n)

    values, dx = jax.jit(lambda r: jax.jvp(apply, (r,), (r,)))(q)
    expected = jnp.where(
        q < k[0],
        d[0] / q**2,
        jnp.where(
            q <= k[n - 1], profile(q), d[n - 1] * (jnp.minimum(q, k[-1]) / k[n - 1]) ** 1.25 / q**2
        ),
    )
    np.testing.assert_allclose(values, expected, rtol=1e-14)
    h = 1e-5
    fd = (apply(q * (1 + h)) - apply(q * (1 - h))) / (2 * h)
    i = [0, 2, 3, 4, 6, 7, 8]
    np.testing.assert_allclose(dx[:, i], fd[:, i], rtol=1e-8)
    with pytest.raises(ValueError):
        density_on_rays(k, d[None, :], q, 2)
