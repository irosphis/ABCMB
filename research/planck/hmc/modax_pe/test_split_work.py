"""Check impulse attribution, conserved coordinates and corrupted endpoints."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from blackjax.mcmc.integrators import IntegratorState

from .kick_groups import interleave, rotate_core
from .split_work import decompose, profile


def test_rotation_volume_with_mixed_center_and_inactive_tail():
    center = jnp.linspace(-0.8, 0.7, 27)
    y = jnp.linspace(0.1, 1.5, 54)

    def move(y, step):
        q, p = rotate_core(y[:27], y[27:], center, step)
        return jnp.concatenate([q, p])

    z = jax.jit(move)(y, 1.57)
    np.testing.assert_array_equal(z[9:27], y[9:27])
    np.testing.assert_array_equal(z[36:], y[36:])
    np.testing.assert_allclose(move(z, -1.57), y, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(jax.jacfwd(move)(y, 1.57)), 1, rtol=0, atol=1e-14)


def test_first_kick_keeps_the_foreground_to_cosmology_cross_term():
    # With score -x[9]^2 / 2 and x[9] = z[9] + 0.4 z[0], the only
    # nonzero active force is -0.4 x[9]. No optical terms contribute.
    z = jnp.linspace(-0.9, 0.7, 16 * 27).reshape(16, 27)
    center = jnp.zeros_like(z)
    metric = jnp.eye(27).at[9, 0].set(0.4)

    def decode(x):
        return x, jnp.zeros(len(x)), None, None

    def sky(rows, context, *, queue):
        return jnp.zeros((len(rows), 1, 3))

    def joint(rows, context, *, queue):
        c = sky(rows, context, queue=queue)
        return c, jnp.zeros((6, *c.shape))

    def score(x, c):
        return jnp.zeros((len(x), 4)).at[:, 0].set(-0.5 * x[:, 9] ** 2)

    orbit = interleave(
        center, center, 4, decode, joint, sky, score, join_values=True, separate_foreground=True
    )
    p = jnp.cos(z)
    start = IntegratorState(z, p, score(z @ metric.T, None).sum(1), center)
    end, history = jax.jit(lambda s: orbit(s, 0.6, 1, metric, None, None))(start)
    q, v = rotate_core(z, p, center, 0.3)
    expected = -0.4 * (q[:, 9] + 0.4 * q[:, 0])
    np.testing.assert_allclose(history["force"][0, :, 0], expected, atol=1e-14, rtol=0)
    impulse = q.at[:, 0].add(expected).at[:, 9:].set(0)
    x, w = rotate_core(q, v + 0.6 * impulse, center, 0.3)
    np.testing.assert_allclose(end.position, x, atol=1e-14, rtol=0)
    np.testing.assert_allclose(end.momentum, w, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(end.position[:, 9:], z[:, 9:])
    np.testing.assert_array_equal(end.momentum[:, 9:], p[:, 9:])


def test_nested_and_block_updates_cannot_be_mixed():
    z = jnp.zeros((16, 27))
    with pytest.raises(ValueError, match="Separate foreground"):
        interleave(
            z,
            z,
            4,
            None,
            None,
            None,
            None,
            join_values=True,
            inner_steps=2,
            separate_foreground=True,
        )


def test_work_is_measured_before_refresh_even_after_rejection(tmp_path):
    origin = np.zeros((2, 27))
    start, lp = origin.copy(), np.zeros(2)
    np.savez(tmp_path / "initial.npz", z=start, value=lp)
    np.savez(tmp_path / "metric.npz", origin=origin)
    log = dict(integrator="split", separate_foreground=True, blocks=2, completed=4)
    q = np.zeros((2, 2, 2, 27))
    q[..., 0] = 0.5
    q[1, :, :, 10] = 1.5
    p0 = np.ones((2, 2, 27))
    p1 = p0.copy()
    p1[..., 1] = 2.0
    force = -q.copy()
    force[:, 0, :, 0] += 3
    force[:, 0, :, 10] += 4
    accepted = np.zeros((2, 2, 27))
    accepted[0, :, 10] = 1.5
    # The conditional move after a main rejection changes logp and z.
    # Its effect enters the next trial through the initial state only.
    block = dict(
        force=force,
        p0=p0,
        p1=p1,
        position=q,
        z=accepted,
        parts=np.zeros((2, 2, 2, 4)),
        logp=np.asarray([[-2.0, -2.0], [0.0, 0.0]]),
        ld=np.zeros((2, 2, 2)),
        delta=np.asarray([[-1.5, -1.5], [0.5, 0.5]]),
    )
    for j in range(2):
        np.savez(tmp_path / f"block_{j:04d}.npz", **block)
    result = profile(tmp_path, log, 1, 2)
    assert result["proposals"] == 4
    assert result["maximum_energy_mismatch"] == 0
    assert result["blocks"]["foreground"]["fraction"] == 16 / 25
    assert result["blocks"]["foreground"]["net_work_rms"] == 0
    assert result["blocks"]["cosmology"]["net_work_rms"] == 1.625
    with pytest.raises(ValueError, match="Incomplete"):
        profile(tmp_path, log, 1, 5)
    block["delta"][0] += 1
    with pytest.raises(AssertionError):
        decompose(origin, start, lp, block, separate=True)
    block["delta"][0] -= 1
    q[1, 0, 1, 12] = 1e-16
    with pytest.raises(AssertionError):
        decompose(origin, start, lp, block, separate=True)
