"""Compare a restricted orbit to a dense physical Jacobian and fresh reverse launch."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc.integrators import IntegratorState
from score import make_force

from .kick_groups import interleave
from .split_hmc import probe, rotate
from .split_model import grouped_score


@pytest.mark.parametrize("count", [1, 2])
def test_restricted_orbit_against_full_gradient(count):
    rng = np.random.default_rng(195)
    draws = lambda *shape: jnp.asarray(rng.normal(size=shape))
    n = 16
    z, p = draws(n, 27) * 0.12, draws(n, 27) * 0.4
    origin, offset = draws(n, 27) * 0.1, draws(n, 27) * 0.1
    root = jnp.eye(27) * 0.65 + jnp.tril(draws(27, 27), -1) * 0.06
    weights = draws(6, 4, 5) / 4

    def decode(q):
        x = jnp.sinh(q).at[:, 4].add(0.41 * q[:, 3])
        return x, jnp.sum(jnp.log(jnp.cosh(q)), axis=1), None, None

    def score(x, c):
        return jnp.stack(
            (
                -0.3 * (c[:, 3, 2] - x[:, 12]) ** 2,
                c[:, 0, 2] * x[:, 8],
                -0.47 * (c[:, 1, 2] > 0.02),
                -0.5 * jnp.sum(x**2, axis=1),
            ),
            axis=1,
        )

    def sky(x, factor, *, queue=()):
        return jnp.einsum("cd,dij->cij", jnp.sin(x[:, :6]), weights) * factor

    def partial(x, t, bg, factor):
        return sky(x, factor), jnp.einsum("cd,dij->dcij", jnp.cos(x[:, 3:6]), weights[3:]) * factor

    project = grouped_score(partial, make_force(score), tau_only=True)

    def contracted(x, factor, *, queue, contract):
        assert contract
        return project(x, None, None, factor, x)

    def objective(y, factor):
        x, ld, *_ = decode(y @ root.T + offset)
        parts = score(x, sky(x, factor))
        return ld + parts.sum(1)

    dt = 0.9
    orbit = interleave(
        origin,
        offset,
        4,
        decode,
        contracted,
        sky,
        score,
        adjoint=True,
        grid_kicks=True,
        join_values=True,
        separate_foreground=True,
        tau_kick=True,
    )
    launch = jax.jit(lambda initial: orbit(initial, dt, count, root, 0.97, 1.0))
    initial = IntegratorState(z, p, objective(z, 1.0), jnp.zeros_like(z))
    end, path = launch(initial)
    mask = jnp.arange(27) < 9
    kicked = (jnp.arange(27) >= 3) & mask

    def half(q, v):
        x, w = rotate(q, v, origin, dt / 2)
        return jnp.where(mask, x, q), jnp.where(mask, w, v)

    q, v = z, p
    for j in range(count):
        q, v = half(q, v)
        grad = jax.grad(lambda y: objective(y, 0.97).sum())(probe(q))
        np.testing.assert_allclose(path["force"][j, :, 3:9], grad[:, 3:9], rtol=0, atol=2e-13)
        np.testing.assert_allclose(path["force"][j, :, :3], (origin - q)[:, :3], rtol=0, atol=2e-13)
        q, v = half(q, v + jnp.where(kicked, dt * (grad + q - origin), 0.0))
    np.testing.assert_allclose(end.position, q, rtol=0, atol=3e-13)
    np.testing.assert_allclose(end.momentum, v, rtol=0, atol=3e-13)
    np.testing.assert_allclose(end.logdensity, objective(q, 1.0), rtol=0, atol=3e-13)
    np.testing.assert_array_equal(end.position[:, 9:], z[:, 9:])
    reverse, _ = launch(end._replace(momentum=-end.momentum))
    np.testing.assert_allclose(reverse.position, z, rtol=0, atol=3e-13)
    np.testing.assert_allclose(reverse.momentum, -p, rtol=0, atol=3e-13)


def test_reject_wrong_tangent_layout():
    def fake(x, *args):
        c = jnp.zeros((len(x), 4, 9))
        return c, jnp.zeros((6, *c.shape))

    rows = jnp.ones((4, 27))
    with pytest.raises(ValueError, match="3 independent"):
        grouped_score(fake, None, tau_only=True)(rows, None, None, None, rows)
