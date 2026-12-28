"""Check a known pair of active triggers and an inactive radiation mode."""

import numpy as np
import pytest

from .check_rsa_clock import retime, sampled
from .rsa_roots import GRID, STEP, analyze


def model(value):
    # The two roots (clock and opacity) are linear in this test parameter.
    # The third mode does not reach k tau = 240 by the last sample.
    t = (np.arange(10254) - 3) / 512.0 - 20.0
    state = np.zeros((2, 1, len(t), 4))
    state[0, 0, :, 0] = 25.1 + t + 2.0 * value
    state[1, 0, :, 0] = 2.0
    state[0, 0, :, 2] = 5.0 + (t + 6.2 + 3.0 * value) / 10.0
    state[1, 0, :, 2] = 0.3
    state[0, 0, :, 3] = 1.0
    k = np.array([12.0, 15.0, 1.0])
    roots = np.array([-5.1 - 2.0 * value, -6.2 - 3.0 * value])
    cut = np.zeros((2, 1, 3))
    cut[0, 0, :2] = GRID[np.searchsorted(GRID, roots, side="right")]
    cut[0, 0, 2] = 1.0
    saves = np.zeros((2, 1, 4))
    saves[0, 0] = [-7.0, -6.2 + 1.0e-5, -5.1 + 1.0e-5, -1.0]
    return state, k, cut, saves


def test_first_hit_differs_from_the_moving_root():
    step = 1.0e-7
    raw, root, branch, tangent, info = analyze(*model(0.0))
    low = analyze(*model(-step))
    high = analyze(*model(step))
    np.testing.assert_array_equal(raw, low[0])
    np.testing.assert_array_equal(raw, high[0])
    assert np.all((raw >= root) & (raw - root < STEP))
    np.testing.assert_allclose(root, [[-5.1, -6.2, 1.0]], atol=1.0e-13, rtol=0.0)
    np.testing.assert_array_equal(branch, [[0, 1, -1]])
    np.testing.assert_allclose(tangent[0], [[-2.0, -3.0, 0.0]], atol=1.0e-11, rtol=0.0)
    np.testing.assert_allclose(tangent[0], (high[1] - low[1]) / (2.0 * step), atol=2.0e-7)
    assert info["changed_output_slots"] == info["changed_modes"] == 2
    assert info["clock"] == info["opacity"] == 1


def test_refuse_a_wrong_bin_or_a_nonzero_grid_derivative():
    state, k, cut, saves = model(0.0)
    cut[0, 0, 1] -= STEP
    with pytest.raises(AssertionError):
        analyze(state, k, cut, saves)
    cut[1, 0, 1] = 1.0
    with pytest.raises(ValueError, match="zero tangents"):
        analyze(state, k, cut, saves)


def test_retiming_carries_the_opacity_derivative_and_preserves_other_inputs():
    p = np.linspace(-33.0, 0.0, 10000)
    a = np.stack([p**2 + 60.0, p + 1.0])[:, None]
    slope = np.stack([2.0 * p, np.ones_like(p)])[:, None]
    tau = sampled(a, slope)
    u = model(0.0)[0]
    u[0, :, :, 1] = 10.0
    u[1, :, :, 1] = 1.0
    new = retime(u, tau)
    np.testing.assert_array_equal(new[..., 0], tau)
    t = (np.arange(10254) - 3) / 512.0 - 20.0
    np.testing.assert_allclose(tau[0, 0, :-11], t[:-11] ** 2 + 60.0, atol=1.0e-12, rtol=0.0)
    np.testing.assert_array_equal(new[..., [1, 3]], u[..., [1, 3]])
    np.testing.assert_allclose(new[0, ..., 2] * tau[0], 10.0)
    np.testing.assert_allclose(new[1, ..., 2] * tau[0] + new[0, ..., 2] * tau[1], 1.0)
    tau[0, 0, 3] = 0.0
    with pytest.raises(ValueError, match="clock"):
        retime(u, tau)
