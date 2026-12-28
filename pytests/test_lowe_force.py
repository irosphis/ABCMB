"""The additional force must never alter the raw SimAll target."""

import jax
import jax.numpy as jnp
import numpy as np

from research.planck.hmc.lowe_force import LowEForce
from research.planck.hmc.score import make_force


def test_bin_average_and_metric():
    table = -.01*(np.arange(60.)[None, :] - np.array([[10.], [20.]]))**2
    low = LowEForce(table, np.array([2., 3.]), 2, 6)
    with jax.enable_x64(True):
        x = jnp.ones((2, 7)).at[1, 6].set(1.02)
        c = jnp.ones((2, 4, 6)).at[:, 1, 2:4].set(jnp.array([[5.1, 4.6], [8.0, 9.3]]))

        def lookup(x, c):
            return c[:, 1, 2:4]*low.factor/x[:, 6, None]**2

        def discrete(x, c):
            u = lookup(x, c)
            bins = jnp.floor(u).astype(int)
            exact = jnp.asarray(low.table)[jnp.arange(2), bins].sum(-1)
            return jnp.stack((x[:, 0], c[:, 0, 2], exact, -x[:, 1]**2), axis=1)

        def averaged(x, c):
            u = lookup(x, c)
            # Integrate the piecewise constant table by exact overlap.
            i = jnp.arange(60)
            left = jnp.maximum(u[..., None]-1., i)
            right = jnp.minimum(u[..., None]+1., i+1.)
            return jnp.sum(jnp.maximum(right-left, 0.)*table)*.5

        parts, gx, gc = make_force(discrete, low)(x, c)
        original, bx, bc = make_force(discrete)(x, c)
        np.testing.assert_array_equal(parts, original)
        ax, ac = jax.grad(averaged, argnums=(0, 1))(x, c)
        np.testing.assert_allclose(gx-bx, ax, atol=1.e-12)
        np.testing.assert_allclose(gc-bc, ac, atol=1.e-12)
        jac = jnp.ones((6, *c.shape))
        block = low.curvature(x, c, jac, jnp.ones_like(x))
        expected = []
        for y, s in zip(x, c):
            def coord(y2):
                u = s + jnp.sum(y2[:6]-y[:6])
                return lookup(y2[None], u[None])[0]
            du = jax.jacfwd(coord)(y)
            expected.append(.02*du.T@du)
        np.testing.assert_allclose(block, np.mean(expected, axis=0), atol=1.e-11)


def test_clamped_proposal_uses_hard_edges():
    low = LowEForce(np.array([[2., 3., -7.]]), np.ones(1), 2, 6)
    x = jnp.ones((3, 7))
    c = jnp.zeros((3, 4, 3)).at[:, 1, 2].set(jnp.array([-1., 2.5, 9.]))
    _, dc = low.kick(x, c)
    np.testing.assert_allclose(dc[:, 1, 2], [0., -5., 0.])
