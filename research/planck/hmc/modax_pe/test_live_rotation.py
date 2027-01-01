"""A live Gaussian rotation with a discontinuous target and changing spectral derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc.integrators import IntegratorState

from .active_frame import Frame, initial
from .direct_hmc import block
from .live_rotation import geometry, orbit


def joint(q, root, offset):
    # The sign likelihood has odds 1:3, but the kick sees only the Gaussian.
    x = q @ root.T
    smooth = -0.5 * jnp.sum(x * x, axis=1)
    zero = jnp.zeros_like(smooth)
    parts = jnp.stack((smooth, zero, -jnp.log(3.0) * (x[:, 0] > 0), zero), axis=1)
    sky = (x[:, 0] + offset)[:, None, None] ** 2
    columns = jnp.zeros((6, *sky.shape)).at[0, :, 0, 0].set(2 * (x[:, 0] + offset))
    return parts.sum(1), -x @ root, parts, zero, x, sky, columns


def retain(state, tail, sky, accepted, root, enabled, *, columns):
    old, iteration, previous = tail
    y = jnp.where(accepted[:, None, None], sky, old)
    jac = jnp.where(accepted[None, :, None, None], columns, previous)
    return (*state, y, iteration + 1, jac), {}


def test_original_jump_controls_the_scan_and_columns_follow_rejections():
    chains = 32
    x = jnp.zeros((chains, 11))
    root = jnp.eye(x.shape[1])
    v, g, parts, _, _, sky, columns = joint(x, root, 0.4)
    start = (jax.random.PRNGKey(4521), x, v, g, parts, sky, jnp.int32(0), columns)
    kernel = block(None, steps=1, count=768, orbit=orbit(joint, x), after=retain)
    end, trace = jax.jit(kernel)(start, jnp.pi / 2, root, 0.4, None, initial())
    q = np.asarray(trace["z"])[32:, :, 0]
    assert trace["position"].shape == (768, 1, chains, 11)
    assert np.mean(q > 0) == pytest.approx(0.25, abs=0.016)
    assert q.mean() == pytest.approx(-0.5 * np.sqrt(2 / np.pi), abs=0.039)
    assert np.mean(trace["accepted"]) == pytest.approx(0.75, abs=0.02)
    assert (~np.asarray(trace["accepted"][-1])).any()
    np.testing.assert_allclose(end[5][:, 0, 0], (end[1][:, 0] + 0.4) ** 2)
    np.testing.assert_allclose(end[7][0, :, 0, 0], 2 * (end[1][:, 0] + 0.4))
    np.testing.assert_array_equal(end[1][:, 9:], x[:, 9:])


def test_reversibility_after_fitting_the_frame_and_volume():
    dim = 11
    root = jnp.eye(dim).at[9, 2].set(0.3)
    b = jnp.eye(9).at[2, 0].set(0.21).at[3, 3].set(1.13)
    frame = Frame(jnp.linspace(0.1, 0.3, 9), b, jnp.linalg.inv(b))
    center = geometry(root, np.zeros((1, dim)), np.linspace(-0.2, 0.2, dim))
    travel = orbit(joint, center)

    def flow(z):
        x, p = z[:dim][None], z[dim:][None]
        v, g, *_ = joint(x, root, 0.1)
        state = IntegratorState(x, p, v, g)
        end, _, columns = travel(state, 1.43, 1, root, 0.1, None, frame)
        return jnp.concatenate((end.position[0], -end.momentum[0])), columns

    z = jnp.linspace(-0.75, 0.85, 2 * dim)
    y, columns = flow(z)
    np.testing.assert_allclose(flow(y)[0], z, rtol=0, atol=2e-13)
    jac = jax.jacfwd(lambda a: flow(a)[0])(z)
    assert abs(np.linalg.det(jac)) == pytest.approx(1.0, abs=3e-12)
    assert columns[0, 0, 0, 0] == pytest.approx(2 * (y[0] + 0.1))


def test_reject_foreground_mixing():
    with pytest.raises(ValueError):
        geometry(np.ones((10, 10)), np.zeros((2, 10)), np.zeros(10))


def test_optional_frame_and_one_call_at_the_proposed_position():
    calls = []

    def monitored(q, root, offset):
        calls.append(q)
        return joint(q, root, offset)

    x = jnp.full((2, 11), 0.2)
    p = jnp.full_like(x, -0.4)
    root = jnp.eye(11)
    v, g, *_ = joint(x, root, 0.0)
    start = IntegratorState(x, p, v, g)
    travel = orbit(monitored, jnp.zeros_like(x))
    end, _, columns = travel(start, np.pi / 2, 1, root, 0.0)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], end.position)
    np.testing.assert_allclose(end.position[:, :9], p[:, :9], atol=1e-14)
    np.testing.assert_allclose(columns[0, :, 0, 0], 2 * end.position[:, 0])
    with pytest.raises(ValueError, match="one live rotation"):
        travel(start, np.pi / 2, 2, root, 0.0)
    assert len(calls) == 1
