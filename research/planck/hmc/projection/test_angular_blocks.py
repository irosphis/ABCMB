"""Exact full-angle factorization, independent batches and derivative controls."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import angular
from . import angular_blocks as ab


def geometry(length=73, points=104):
    mu, w = np.polynomial.legendre.leggauss(points)
    context = SimpleNamespace(
        lensing_mus=jnp.asarray(np.r_[mu, 1.0]),
        lensing_ws=jnp.asarray(np.r_[w, 0.0]),
        l_top=length + 1,
        lensing_ells=jnp.arange(2, length + 2),
    )
    return angular.geometry(context, block=8)


@pytest.mark.parametrize("width", (1, 6))
def test_analytic_curves(width):
    # Includes the quadrupole, octupole and the high-ell end of the full calculation.
    ell = jnp.array([2.0, 3.0, 4.0, 5.0, 33.0, 101.0, 500.0, 1120.0, 2508.0, 3762.0])
    L = ell * (ell + 1)
    rng = np.random.default_rng(54)
    d = jnp.asarray(rng.normal(size=(12, len(L), width)))
    p = tuple(jnp.asarray(rng.normal(size=(3, len(L), 1))))
    data = jnp.stack((jnp.linspace(0, 1.2e-6, width), jnp.linspace(-1e-7, 0, width)))

    def ordinary(y):
        return jnp.stack(angular._correlations(p, y[0], y[1], (d, L[:, None]), correction=False))

    def proposed(y):
        return jnp.stack(ab.correlations(p, y[0], y[1], (d, ab.multipoles(ell))))

    np.testing.assert_allclose(ordinary(data), proposed(data), rtol=2e-14, atol=2e-14)
    tangent = jnp.asarray(rng.normal(size=data.shape)) * 1e-6
    np.testing.assert_allclose(
        jax.jvp(ordinary, (data,), (tangent,))[1],
        jax.jvp(proposed, (data,), (tangent,))[1],
        rtol=3e-14,
        atol=1e-13,
    )


@pytest.mark.parametrize("separate,response", [(False, False), (True, False), (True, True)])
def test_full_map(separate, response):
    geom = geometry()
    rng = np.random.default_rng(101)
    base = jnp.array(rng.normal(size=(2, 4, 73)))

    def batched(x, proposed):
        def one(z):
            parts = geom, z[:3], z[3] * 1e-13, 57
            ans = (
                ab.correlate(*parts, separate=separate, response=response)
                if proposed
                else angular.correlate(*parts)
            )
            return jnp.stack(ans)

        return jax.vmap(one)(x)

    reference = lambda x: batched(x, False)
    variant = lambda x: batched(x, True)
    seed = jnp.zeros_like(base).at[0].set(1.0)
    (value, dot) = jax.jit(lambda x, v: jax.jvp(variant, (x,), (v,)))(base, seed)
    control, jvp = jax.jvp(reference, (base,), (seed,))
    np.testing.assert_allclose(value, control, rtol=2e-11, atol=2e-13)
    np.testing.assert_allclose(dot, jvp, rtol=2e-11, atol=2e-13)
    np.testing.assert_array_equal(dot[1], np.zeros_like(dot[1]))
    cot = jnp.asarray(rng.normal(size=value.shape))

    def grad(fn):
        return jax.grad(lambda x: jnp.vdot(fn(x), cot))(base)

    np.testing.assert_allclose(grad(variant), grad(reference), rtol=2e-11, atol=2e-13)


def test_guard():
    geom = geometry(7, 20)
    for v in (geom, angular.CorrectionGeometry(*geom)):
        with pytest.raises(ValueError):
            ab.correlate(v, jnp.ones((3, 7)), jnp.ones(7, dtype=jnp.float32), 4)
    with pytest.raises(ValueError):
        ab.correlate(angular.CorrectionGeometry(*geom), jnp.ones((3, 7)), jnp.ones(7), 4)
