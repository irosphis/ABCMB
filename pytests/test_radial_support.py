"""Check the exact zero regions and the moving-mesh JVP of the optional taper."""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.planck.hmc.projection.options import Projection
from research.planck.hmc.projection.support import BANDS, START, STOP, lengths, window


@pytest.mark.parametrize("mode", BANDS)
def test_late_support(mode):
    _, low, high = BANDS[mode]
    k = jnp.array([1.e-4, low, (low+high)/2., high, .4])
    t = jnp.array([-7., START, .57*START+.43*STOP, STOP, -.2])
    evaluate = lambda x: window(x, k, mode)
    w, dw = jax.jvp(evaluate, (t,), (jnp.ones_like(t),))
    np.testing.assert_array_equal(w[:2], 1.)
    np.testing.assert_array_equal(w[:, :2], 1.)
    np.testing.assert_array_equal(w[3:, 3:], 0.)
    np.testing.assert_array_equal(dw[3:, 3:], 0.)
    assert np.all(dw[2, 2:] < 0.)
    step = 1.e-5
    approx = (evaluate(t+step)-evaluate(t-step))/(2*step)
    np.testing.assert_allclose(approx[2], dw[2], atol=1.e-9, rtol=1.e-9)
    limits = lengths(jnp.stack((t, t-10., t+10.)))
    assert limits.dtype == jnp.int32
    np.testing.assert_array_equal(limits, [3, len(t), 0])


def test_support_cli():
    parser = argparse.ArgumentParser()
    Projection.arguments(parser)
    reference = Projection.parse(parser.parse_args([]), parser)
    assert reference.support == "full" and "support" not in reference.options()
    for name in BANDS:
        opts = parser.parse_args(["--radial-support", name])
        assert Projection.parse(opts, parser).options()["support"] == name
    with pytest.raises(ValueError):
        Projection(support="unbounded")
