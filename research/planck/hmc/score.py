"""Use the exact value for MH and the three smooth terms for the kick."""

import jax
import jax.numpy as jnp


def make_force(score, lowe=None):
    def batch(x, c):
        def smooth(y, cube):
            parts = score(y, cube)
            return (parts[:, 0] + parts[:, 1] + parts[:, 3]).sum(), parts

        (_, parts), (gx, gc) = jax.value_and_grad(smooth, argnums=(0, 1), has_aux=True)(x, c)
        if lowe is not None:
            px, pc = lowe.kick(x, c)
            gx, gc = gx+px, gc+pc
        return parts, gx, gc

    return jax.jit(batch)


@jax.jit
def pullback(gx, gc, jac):
    return gx.at[:, :6].add(jnp.einsum("dijk,ijk->id", jac, gc))
