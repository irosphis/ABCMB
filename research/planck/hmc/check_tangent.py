"""Exercise the fixed-force proposal and corrected transition on a known distribution."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.mcmc.hmc import flip_momentum

from dynamics import integrator
from tangent import anchor, correct, dynamics


def exercise():
    if not jax.config.x64_enabled:
        raise ValueError("Run in FP64")
    chains, dim, steps, dt = 8, 6, 5, .265
    root = jnp.eye(dim)
    ref = jnp.zeros(dim)
    jac = jnp.eye(dim).reshape(dim, 1, dim)
    sides = jnp.zeros((dim, 2, dim, 1, dim))
    sides = sides.at[0, 0, 0, 0, 1].set(.05)
    sides = sides.at[0, 1, 0, 0, 1].set(-.05)
    local = anchor(ref, jnp.ones(dim), jnp.zeros((1, dim)), jac, sides, 1.)

    def decode(q):
        return q, jnp.zeros(len(q)), jnp.ones_like(q), jnp.zeros_like(q)

    def bogus(x, c):
        # Deliberately wrong quadratic, curved coordinate and spurious energy.
        return jnp.stack((-.42*jnp.sum(c*c, axis=(1, 2)), .04*x[:, 1],
                          33.*x[:, 2], jnp.zeros(len(x))), axis=1)

    def exact(x):
        zero = jnp.zeros(len(x))
        return jnp.stack((-.5*(x*x).sum(-1), zero,
                          jnp.where(x[:, 0] >= 0., jnp.log(4.), 0.), zero), axis=1)

    gradient, propose = dynamics(decode, bogus, None, steps)
    z = jnp.linspace(-1., .8, chains*dim).reshape(chains, dim)
    g, _ = gradient(z, root, local)
    initial = z, exact(z).sum(axis=1), g
    np.testing.assert_allclose(local.spectra(z)[:, 0, 1], z[:, 1]+.025*z[:, 0]**2)
    key = jax.random.PRNGKey(10224)
    _, _, start, end, _, _, _ = propose(key, *initial, root, local, dt)
    rev = flip_momentum(end)
    step = integrator(lambda q: (jnp.zeros(len(q)), gradient(q, root, local)[0]))
    for _ in range(steps):
        rev = step(rev, dt)
    rev = flip_momentum(rev)
    err = max(float(abs(a-b).max()) for a, b in zip(rev[:2], start[:2]))
    assert err < 5.e-13

    def move(carry, _):
        key, state = carry
        key, keys, s, t, x, ld, _ = propose(key, *state, root, local, dt)
        new, accept, _, _ = correct(keys, s, t, exact(x), ld)
        return (key, new), (new[0], accept, new[1])

    positions, accepted, logp = jax.lax.scan(move, (key, initial), None, length=11264)[1]
    np.testing.assert_allclose(logp, jax.vmap(exact)(positions).sum(-1), atol=1.e-12)
    x = np.asarray(positions[1024:])
    frac = float(np.mean(x[..., 0] >= 0.))
    mean = x.mean(axis=(0, 1))
    second = np.mean(x**2, axis=(0, 1))
    expected = np.zeros(dim)
    expected[0] = .6*np.sqrt(2./np.pi)
    np.testing.assert_allclose(frac, .8, atol=.012)
    np.testing.assert_allclose(mean, expected, atol=.025)
    np.testing.assert_allclose(second, np.ones(dim), atol=.03)
    return dict(reversal=err, positive_probability=frac, mean=mean.tolist(),
                second_moment=second.tolist(), acceptance=float(np.mean(np.asarray(accepted[1024:]))),
                chains=chains, samples_per_chain=len(x), expected_mean=expected.tolist())


if __name__ == "__main__":
    print(json.dumps(exercise(), allow_nan=False, indent=2))
