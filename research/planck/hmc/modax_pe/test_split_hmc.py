"""Test split, value-only endpoint acceptance and reversibility on analytic targets."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc.integrators import IntegratorState

from .direct_hmc import block
from .roundtrip import compare, instrument, reverse
from .split_hmc import split


def problem(center, offset=False):
    def force(q, root, barrier):
        # The first coordinate depends on the second but not vice versa.
        # This nonconservative approximation is deliberately biased.
        u = q - center
        g = -u
        if offset:
            g = g.at[:, 0].add(0.24 + 0.28 * jnp.tanh(u[:, 1]))
        # A corrupt score here must not enter Metropolis.
        bogus = jnp.full((len(q), 4), 7.0) * q[:, :1]
        return bogus.sum(-1), g, bogus, -bogus[:, 0], q, q

    def endpoint(q, root, barrier):
        u = q - center
        z = jnp.zeros(len(q))
        smooth = -0.5 * jnp.sum(u**2, axis=-1)
        jump = jnp.where(u[:, 0] > 0, barrier, 0.0)
        return jnp.stack([smooth, z, jump, z], -1), z, q, q

    return force, endpoint


@pytest.mark.parametrize("kicks", [1, 2, 3])
def test_volume_reverse_and_endpoint(kicks):
    center = jnp.array([[-0.3, 0.47]])
    orbit = split(center, *problem(center, offset=True))

    def mapping(zp):
        q, p = jnp.split(zp[None], 2, axis=1)
        initial = IntegratorState(q, p, jnp.ones(1), 1e10 * jnp.ones_like(p))
        last, _ = orbit(initial, 0.61, kicks, None, 0.4)
        return jnp.concatenate([last.position, -last.momentum], axis=-1)[0]

    z = jnp.array([0.08, 0.11, -0.23, 0.54])
    np.testing.assert_allclose(mapping(mapping(z)), z, rtol=0, atol=2.0e-14)
    np.testing.assert_allclose(abs(np.linalg.det(jax.jacfwd(mapping)(z))), 1.0, rtol=1e-13)


def test_discrete_target():
    """At pi/2 the Gaussian flows are independent proposals. The table changes their weights."""
    center = jnp.arange(16, dtype=jnp.float64).reshape(8, 2) / 5
    root = jnp.eye(2)
    force, final = problem(center)
    terms = final(center, root, np.log(4.0))[0]
    init = (jax.random.PRNGKey(26715), center, terms.sum(-1), jnp.zeros_like(center), terms)
    length = 4096
    kernel = jax.jit(block(None, steps=1, count=length, orbit=split(center, force, final)))
    for jump, desired in [(np.log(4.0), 0.8), (0.0, 0.5)]:
        _, history = kernel(init, np.pi / 2, root, jump)
        np.testing.assert_allclose(history["position"][:, -1], center + history["p0"], atol=1e-14)
        u = np.asarray(history["z"] - center)[64:]
        assert abs(np.mean(u[..., 0] > 0) - desired) < 0.019
        assert abs(np.mean(u[..., 1])) < 0.04
        assert abs(np.mean(u**2) - 1.0) < 0.04
        np.testing.assert_allclose(history["logp"], history["retained"].sum(-1), atol=1e-13)


def test_full_resimulation_of_raw_orbits():
    center = jnp.array([[-0.2, 0.6], [1.0, -0.2]])
    kick, end = problem(center, offset=True)
    q = center - 0.2
    start = end(q, None, 1.4)[0]
    state = (jax.random.PRNGKey(46), q, start.sum(-1), jnp.zeros_like(q), start)
    run, disabled = instrument(
        block(None, steps=2, count=24, orbit=split(center, kick, end)), state, 24
    )
    run = jax.jit(run)
    _, trace = run(state, 0.59, jnp.eye(2), 1.4, disabled)
    _, back = run(state, 0.59, jnp.eye(2), 1.4, reverse(trace))
    assert 0 < trace["accepted"].sum() < trace["accepted"].size
    report = compare(state, trace, back)
    assert report["max_log_ratio"] < 1.0e-12


def test_contracted_force_in_nontrivial_coordinates():
    """Pull back every coordinate and the log determinant exactly once."""
    from .split_hmc import contracted

    def decode(q):
        x = jnp.exp(q)
        return x, q.sum(axis=1), None, None

    def score(x, t):
        a, b, c = x.T
        smooth = -a * b + t * jnp.log(c)
        # The isolated step has no role in the force.
        return jnp.stack([smooth, -(c**2), -jnp.floor(a), -b * b], axis=-1)

    def projected(x, t, *, contract):
        assert contract

        def smooth(u):
            v = score(u, t)
            return (v[:, 0] + v[:, 1] + v[:, 3]).sum()

        return x[:, None, :], score(x, t), jax.grad(smooth)(x)

    with jax.enable_x64():
        z = jnp.array([[0.4, -0.3, 0.1], [-0.1, 0.2, -0.1]])
        root = jnp.array([[0.4, 0.1, -0.1], [0.3, 0.6, 0.2], [0.0, 0.3, 0.2]])
        kick = jax.jit(contracted(projected, decode))
        value, g, parts, ld, x, c = kick(z, root, 0.5)

        def expected(v):
            rows, jac = decode(v @ root.T)[:2]
            return (score(rows, 0.5).sum(axis=1) + jac).sum()

        np.testing.assert_allclose(g, jax.grad(expected)(z), rtol=1.0e-13, atol=1.0e-14)
        np.testing.assert_allclose(parts, score(x, 0.5), atol=1.0e-14)
        np.testing.assert_allclose(value, parts.sum(axis=1) + ld, rtol=1.0e-14)
        np.testing.assert_allclose(c[:, 0], x, atol=1.0e-14)
        np.testing.assert_allclose(g[0], kick(z.at[1].set(0), root, 0.5)[1][0], atol=1.0e-14)


def test_momentum_error_cancels_the_common_rotation_force():
    from .kick_error import compare as compare_forces

    a = np.ones((4, 27))
    b = a.copy()
    b[2:, 0] += 3
    b[2:, 1] += 4
    record = compare_forces(a, b, 0.2, 2)
    assert record["held_out_momentum_l2"]["max"] == 0
    assert record["momentum_l2"]["max"] == 1
    assert record["relative_all27"]["max"] == pytest.approx(5 / np.sqrt(27))
    with pytest.raises(ArithmeticError):
        compare_forces(0 * a, b, 0.2, 2)
    with pytest.raises(ValueError):
        compare_forces(a, b, -0.1, 2)


def test_grouped_columns_match_separate_whitened_forces():
    from score import make_force
    from .split_model import grouped_score
    from .split_hmc import contracted

    rng = np.random.default_rng(9)
    z = jnp.array(rng.normal(size=(16, 27)))
    root = jnp.eye(27).at[4, 23].set(0.15)
    weights = jnp.array(rng.normal(size=(6, 4, 5)))

    def decode(q):
        return jnp.sinh(q), jnp.sum(jnp.log(jnp.cosh(q)), axis=-1)

    def theory(rows):
        return jnp.einsum("ij,jkl->ikl", jnp.sin(rows[:, :6]), weights)

    def score(rows, c):
        return jnp.stack(
            (
                rows[:, 8] * c[:, 0, 2],
                c[:, 2, 1] ** 2,
                jnp.floor(c[:, 1, 3]),
                -0.05 * jnp.sum(rows**2, axis=1),
            ),
            axis=1,
        )

    def optics(h, t, b, arrays):
        return theory(h), jnp.einsum("ij,jkl->jikl", jnp.cos(h[:, :6]), weights)

    def reference(position):
        x, ld = decode(position @ root.T)
        parts = score(x, theory(x))
        return (parts.sum(-1) + ld).sum()

    project = grouped_score(optics, make_force(score))

    def joint(x, arrays, *, contract):
        assert contract
        return project(x, None, None, arrays, x)

    force = contracted(joint, decode)
    batch = jax.jit(jax.vmap(lambda p: force(p, root, None)))
    result = batch(z.reshape(4, 4, -1))
    np.testing.assert_allclose(
        result[1].reshape(z.shape), jax.grad(reference)(z), rtol=1.0e-11, atol=1.0e-11
    )
    np.testing.assert_allclose(result[0].sum(), reference(z), rtol=1.0e-12, atol=1.0e-12)
