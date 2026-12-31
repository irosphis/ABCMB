"""Full and tapered angular corrections with independent C++ and JAX implementations."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import angular, angular_batch, angular_blocks, angular_ffi
from .test_angular_batch import checked_launch


def rule(fraction, length=92, points=125):
    mu, w = np.polynomial.legendre.leggauss(points)
    return angular.geometry(
        SimpleNamespace(
            lensing_mus=jnp.asarray(np.r_[mu, 1.0]),
            lensing_ws=jnp.asarray(np.r_[w, 0.0]),
            l_top=length + 1,
            lensing_ells=jnp.arange(2, length + 2),
        ),
        block=8,
        fraction=fraction,
    )


@pytest.mark.parametrize("fraction", (1.0, 0.125))
def test_residual_value_jvp_and_pullback(tmp_path, fraction):
    n = 69
    geom = rule(fraction)
    calls = []
    binding = checked_launch(tmp_path, 1, 2, calls, attenuation="residual")
    sums = angular_ffi.differentiated(binding, residual=True)
    rng = np.random.default_rng(27931)
    q = jnp.asarray(rng.uniform(size=(3, 4, 92)))

    def apply(one):
        def row(x):
            return jnp.stack(one(geom, x[:3], x[3] * 1e-13, n))

        return jax.jit(jax.vmap(row))

    def launch(*a):
        return angular_blocks.correlate(*a, separate=True, kernel=sums)

    control, active = apply(angular.correlate), apply(launch)
    expected, result = jax.block_until_ready((control(q), active(q)))
    assert len(calls) == 1
    np.testing.assert_allclose(result, expected, rtol=3e-13, atol=1e-13)
    zeros = q.at[:, 3].set(0)
    res = np.asarray(active(zeros))
    np.testing.assert_array_equal(res[:, :3], q[:, :3, :n])
    np.testing.assert_array_equal(res[:, 3:], 0.0)
    tangent = jnp.asarray(rng.normal(size=q.shape))
    dy = lambda f: jax.jvp(f, (q,), (tangent,))[1]
    np.testing.assert_allclose(dy(active), dy(control), rtol=3e-12, atol=1e-13)
    weight = jnp.asarray(rng.normal(size=expected.shape))
    adjoint = lambda f: jax.grad(lambda z: jnp.vdot(f(z), weight))(q)
    np.testing.assert_allclose(adjoint(active), adjoint(control), rtol=2e-12, atol=1e-13)
    if fraction == 1.0:
        # With a complete Gauss rule the unlensed part is integrated exactly.
        unwindowed = jax.jit(
            jax.vmap(lambda x: jnp.stack(angular.correlate(tuple(geom), x[:3], x[3] * 1e-13, n)))
        )
        np.testing.assert_allclose(result, unwindowed(q), rtol=1e-10, atol=5e-11)
    with pytest.raises(ValueError):
        launch(tuple(geom), q[0, :3], q[0, 3], n)


def test_explicit_residual_mode():
    with pytest.raises(ValueError):
        angular_batch.source(7, attenuation="residual")
    with pytest.raises(ValueError):
        angular_blocks.correlate(rule(0.125), jnp.ones((3, 92)), jnp.ones(92), 36)
