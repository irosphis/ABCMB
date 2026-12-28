"""Fixed ABCMB spectral derivatives for reversible proposals only.

An endpoint always needs a fresh, direct solve. The start value is the
previously accepted exact value. None of the proposal potentials appear
in the acceptance probability or the saved posterior.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dynamics import decide, integrator, refresh
from score import make_force


class Taylor(NamedTuple):
    origin: jax.Array
    scale: jax.Array
    c: jax.Array
    first: jax.Array
    second: jax.Array | None

    def spectra(self, x):
        u = (x[:, :6]-self.origin)/self.scale
        linear = jnp.einsum("bd,dij->bij", u, self.first)
        if self.second is None:
            return self.c+linear
        quadratic = jnp.einsum("bde,deij->bij", u[:, :, None]*u[:, None, :], self.second)
        return self.c+linear+.5*quadratic


def anchor(origin, scale, c, jac, sides=None, radius=None):
    """Use six direct ABCMB spectral JVPs and optional symmetric differences of JVPs."""
    scale = jnp.asarray(scale[:6])
    first = jac*scale[:, None, None]
    second = None
    if sides is not None:
        if sides.shape != (6, 2, 6, *c.shape) or radius is None or not np.isfinite(radius) or radius <= 0:
            raise ValueError("Expected pairs of six directional derivatives at positive step size")
        delta = (sides[:, 0]-sides[:, 1])*scale[None, :, None, None]/(2.*radius)
        second = .5*(delta+delta.swapaxes(0, 1))
    return Taylor(jnp.asarray(origin[:6]), scale, c, first, second)


def dynamics(decode, score, lowe, steps, *, coupled=False):
    """Compile the entire cheap proposal. Keep the expensive endpoint independent."""
    if steps < 1:
        raise ValueError("The leapfrog count must be positive")
    force = make_force(score, lowe)

    def gradient(z, root, coefficients):
        if coupled:
            (x, ld), reverse = jax.vjp(lambda q: decode(q)[:2], z @ root.T)
        else:
            x, _, dx, dld = decode(z @ root.T)
        cube, to_x = jax.vjp(coefficients.spectra, x)
        _, gx, gc = force(x, cube)
        full = gx+to_x(gc)[0]
        if coupled:
            g = reverse((full, jnp.ones_like(ld)))[0]@root
        else:
            g = (full*dx+dld)@root
        # Any position-only finite kick defines a shear. This also covers a
        # step outside the domain of the local expansion, not an invalid
        # exact endpoint. Count such fallbacks explicitly.
        good = jnp.all(jnp.isfinite(g), axis=-1)
        return jnp.where(good[:, None], g, 0.), good

    @jax.jit
    def propose(key, z, logp, grad, root, coefficients, dt):
        key, keys, start = refresh(key, z, logp, grad)

        def force_only(y):
            g, good = gradient(y, root, coefficients)
            # This slot is only a marker until the exact endpoint arrives.
            return good.astype(y.dtype), g

        verlet = integrator(force_only)

        def move(state, _):
            nxt = verlet(state, dt)
            return nxt, nxt.logdensity

        end, good = jax.lax.scan(move, start, None, length=steps)
        x, ld, _, _ = decode(end.position @ root.T)
        return key, keys, start, end, x, ld, jnp.sum(good == 0., axis=0)

    return jax.jit(gradient), propose


@jax.jit
def correct(keys, start, end, exact_parts, log_transform):
    """BlackJAX accept/reject using the unsmoothed target, including raw SimAll."""
    actual = jnp.sum(exact_parts, axis=-1)+log_transform
    end = end._replace(logdensity=actual)
    state, accept, prob, delta = decide(keys, start, end)
    return (state.position, state.logdensity, state.logdensity_grad), accept, prob, delta
