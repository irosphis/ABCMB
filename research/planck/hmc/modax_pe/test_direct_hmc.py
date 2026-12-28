"""Regress the direct BlackJAX interface independently of CMB physics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .bridge import host_tree, spectrum
from .direct_hmc import block, value_force


def model(example):
    @jax.jit
    def host(u):
        return dict(values=jnp.sin(u), slopes=jnp.cos(u), flags=jnp.asarray([1, 2], jnp.int32))

    background, info = host_tree(host, example[:, :6])
    assert info == dict(leaves=3, buffers=2, bytes=200)

    def joint(u, matrix):
        terms = background(u)
        sky = (terms["values"] @ matrix) * terms["flags"]
        jac = jnp.einsum("bd,de,e->dbe", terms["slopes"], matrix, terms["flags"])
        return sky, jac

    def decode(z):
        return z, -0.07 * jnp.sum(z * z, axis=-1), None, None

    def score(x, c):
        # Give the lookup term a smooth dependence too. This catches any
        # accidental contribution to the momentum kick even away from bins.
        return jnp.stack(
            (
                -0.5 * c[:, 0] ** 2,
                -0.1 * (c[:, 1] - x[:, 6]) ** 2,
                0.75 * jnp.sign(c[:, 1]) + 2.0 * c[:, 0],
                -0.5 * jnp.sum(x * x, axis=1),
            ),
            axis=-1,
        )

    return joint, score, decode


def fixture():
    z = jnp.array(
        [[-0.2, 0.3, 0.1, 0.07, 0.2, -0.3, 0.14], [0.1, 0.4, 0.2, -0.2, 0.1, 0.22, -0.05]]
    )
    root = jnp.eye(7).at[1, 3].set(0.4).at[6, 0].set(0.8)
    matrix = jnp.arange(12).reshape(6, 2) / 12.0
    return z, root, matrix


@pytest.mark.parametrize("wrapper", [False, True])
def test_joint_derivative_and_scan(wrapper):
    if wrapper:
        pytest.importorskip("modax")
    z, root, matrix = fixture()
    joint, score, decode = model(z)
    fn = value_force(joint, score, decode, independent=wrapper)
    value, grad, parts, ld, _, _ = jax.jit(fn)(z, root, matrix)

    def exact(pos):
        x, j, *_ = decode(pos @ root.T)
        c = (jnp.sin(x[:, :6]) @ matrix) * jnp.array([1.0, 2.0])
        terms = score(x, c)
        smooth = terms[:, 0] + terms[:, 1] + terms[:, 3] + j
        return jnp.sum(smooth), (terms.sum(-1) + j, terms, j)

    (_, ref), der = jax.value_and_grad(exact, has_aux=True)(z)
    for a, b in zip((value, parts, ld), ref, strict=True):
        np.testing.assert_allclose(a, b, atol=1.0e-13)
    np.testing.assert_allclose(grad, der, atol=1.0e-13)
    state = (jax.random.PRNGKey(3), z, value, grad, parts)
    move = jax.jit(block(fn, steps=3, count=5))
    end, log = move(state, 0.23, root, matrix)
    from .replay_direct import trace

    info = trace(
        dict(
            z=np.asarray(z),
            force=np.asarray(grad),
            parts=np.asarray(parts),
            ld=np.asarray(ld),
            value=np.asarray(value),
        ),
        [dict(jax.device_get(log), x=np.asarray(log["z"] @ root.T))],
        0.23,
        3,
        lambda q: tuple(map(np.asarray, decode(q @ root.T)[:2])),
    )
    assert info["decisions"] == 10
    assert info["acceptances"] == int(log["accepted"].sum())
    assert sum(info["effect_of_including_lowE"].values()) == info["changed_without_lowE"]
    diffs = np.diff(np.concatenate((z[None], log["z"])), axis=0)
    np.testing.assert_allclose(info["mean_squared_jump_in_z"], np.mean(np.sum(diffs**2, axis=-1)))
    previous_e = np.concatenate((parts[None, :, 2], log["retained"][:-1, :, 2]), axis=0)
    jumps = log["parts"][:, -1, :, 2] - previous_e
    np.testing.assert_allclose(info["lowE_change_rms"], np.sqrt(np.mean(jumps**2)))
    smooth = log["delta"] - jumps
    np.testing.assert_allclose(
        info["smooth_log_ratio_rms"], np.sqrt(np.mean(smooth**2)), atol=1e-12
    )
    # Independent, explicit updates and a reconstruction of each MH ratio.
    current = z
    previous = value
    force = grad
    for i in range(5):
        q = current
        p = log["p0"][i]
        g = force
        for step in range(3):
            p = p + 0.115 * g
            q = q + 0.23 * p
            (_, raw), g = jax.value_and_grad(exact, has_aux=True)(q)
            p = p + 0.115 * g
            np.testing.assert_allclose(log["position"][i, step], q, atol=1.0e-12)
            np.testing.assert_allclose(log["parts"][i, step], raw[1], atol=1.0e-12)
            np.testing.assert_allclose(log["force"][i, step], g, atol=1.0e-12)
        delta = raw[0] - previous + 0.5 * jnp.sum(log["p0"][i] ** 2 - p**2, axis=-1)
        np.testing.assert_allclose(log["delta"][i], delta, atol=1.0e-12)
        take = log["accepted"][i]
        current = jnp.where(take[:, None], q, current)
        previous = jnp.where(take, raw[0], previous)
        force = jnp.where(take[:, None], g, force)
    np.testing.assert_allclose(end[1], current, atol=1.0e-12)
    np.testing.assert_allclose(end[2], previous, atol=1.0e-12)
    np.testing.assert_allclose(end[3], force, atol=1.0e-12)
    assert np.any(log["accepted"]) and not np.all(log["accepted"])


def test_rejects_inconsistent_shapes():
    z, root, matrix = fixture()
    tree, _ = host_tree(lambda a: (a, a + 1.0), z)
    with pytest.raises(ValueError, match="batch"):
        tree(z[:1])
    wrong = spectrum(lambda x: (x, x[None]), independent=False)
    with pytest.raises(ValueError, match="Jacobian"):
        jax.jvp(wrong, (z,), (z,))
    with pytest.raises(ValueError):
        block(lambda x: x, steps=0, count=3)
