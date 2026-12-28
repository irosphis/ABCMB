"""Check the coupled transform and force without loading any Planck data."""

import jax
import jax.numpy as jnp
import numpy as np

from dynamics import amplitude_coordinates, coordinates
from tangent import anchor, dynamics
from target import CENTER, COSMO, COSMO_SCALE


def check():
    if not jax.config.x64_enabled:
        raise ValueError("Use JAX_ENABLE_X64=true")
    base = coordinates(COSMO, CENTER, COSMO_SCALE, {})
    inverse, forward = amplitude_coordinates(*base, CENTER, COSMO_SCALE)
    rng = np.random.default_rng(4112)
    z = jnp.asarray(rng.normal(size=(32, 6))*6.)
    q = z.at[:, 3].set(jnp.linspace(-40., 40., len(z)))
    q = q.at[:, 4].set(q[:, 3]*2.*COSMO_SCALE[3]/COSMO_SCALE[4])
    x, ld, _, _ = forward(q)
    np.testing.assert_allclose(x[:, 4]-2*x[:, 3], CENTER[4]-2*CENTER[3], atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(inverse(np.asarray(x)), q, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(jax.jit(lambda x: inverse(x, jnp))(x), q, atol=1.e-12, rtol=0.)
    jac = jax.jacfwd(lambda u: forward(u)[0])
    np.testing.assert_allclose(jac(jnp.zeros(6)), np.diag(COSMO_SCALE), atol=1.e-15)
    _, d = jnp.linalg.slogdet(jax.vmap(jac)(q))
    np.testing.assert_allclose(ld, d, atol=1.e-12, rtol=0.)

    def toy(x, c):
        return jnp.stack((-.3*(c*c).sum(axis=(1, 2)), x[:, 4]**2, jnp.zeros(len(x)), x[:, 3]), -1)

    local = anchor(CENTER, COSMO_SCALE, jnp.zeros((1, 6)),
                   (jnp.eye(6)/COSMO_SCALE).reshape(6, 1, 6))
    root = jnp.eye(6)+jnp.asarray(rng.normal(size=(6, 6))*.08)
    force, _ = dynamics(forward, toy, None, 5, coupled=True)
    g, ok = force(z, root, local)
    assert np.all(ok)

    def log_density(v):
        x, ld = forward(v@root.T)[:2]
        return toy(x, local.spectra(x)).sum()+ld.sum()

    np.testing.assert_allclose(g, jax.grad(log_density)(z), rtol=1.e-12, atol=1.e-12)
    for i in range(6):
        h = jnp.zeros(6).at[i].set(1.e-4)
        fd = (log_density(z+h)-log_density(z-h))/(2.e-4)
        np.testing.assert_allclose(fd, g[:, i].sum(), rtol=1.e-7, atol=1.e-7)
    print("Passed inverse, ridge, Jacobian and six force directions")


if __name__ == "__main__":
    check()
