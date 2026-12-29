"""Check the two per-angle responses with independent spectra and deflection seeds."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .angular import correlate, geometry


def small_geometry(n, fraction):
    mu, w = np.polynomial.legendre.leggauss(n + 4)
    ss = SimpleNamespace(
        lensing_mus=jnp.asarray(np.r_[mu, 1.0]),
        lensing_ws=jnp.asarray(np.r_[w, 0.0]),
        l_top=n + 1,
        lensing_ells=jnp.arange(2, n + 2),
    )
    return geometry(ss, block=8, fraction=fraction)


@pytest.mark.parametrize("fraction", [None, 0.75])
def test_two_responses_reconstruct_six_columns(fraction):
    n = 40
    geom = small_geometry(n, fraction)
    rng = np.random.default_rng(45)
    v = rng.normal(size=(7, 2, 4, n))
    v[:, :, 3] *= 1.0e-4 / np.arange(2, n + 2) ** 3
    v[0, :, 3] = abs(v[0, :, 3])
    v[1, :, 3] = 0
    v[2, :, :3] = 0
    v = jnp.asarray(v)

    def run(x, flag):
        def predict(a):
            return jnp.stack(correlate(geom, a[:3], a[3], n - 1, response=flag))

        return jax.vmap(predict)(x)

    @jax.jit
    def both(x):
        def transform(flag):
            return jax.vmap(
                lambda dx: jax.jvp(lambda y: run(y, flag), (x[0],), (dx,)), out_axes=(None, 0)
            )(x[1:])

        return transform(False), transform(True)

    (a, da), (b, db) = both(v)
    np.testing.assert_allclose(a, b, rtol=1.0e-12, atol=1.0e-13)
    np.testing.assert_allclose(da, db, rtol=1.0e-11, atol=1.0e-12)
    h = 1.0e-4
    fd = (run(v[0] + h * v[-1], False) - run(v[0] - h * v[-1], False)) / (2 * h)
    np.testing.assert_allclose(db[-1], fd, rtol=2.0e-6, atol=1.0e-8)
    # Verify the transposed rule as well, including non-scalar batches.
    bar = jnp.asarray(rng.normal(size=a.shape))

    def transpose(flag):
        return jax.grad(lambda y: jnp.vdot(bar, run(y, flag)))(v[0])

    np.testing.assert_allclose(transpose(True), transpose(False), rtol=2.0e-10, atol=1.0e-10)
