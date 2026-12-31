"""Guard the handoff from directly emitted five-field saves to the optical contraction."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from projection import wave_sum
from .time_device import data_for_projection

jax.config.update("jax_enable_x64", True)


class Clock(NamedTuple):
    tau0: jax.Array

    def tau(self, t):
        return t


def test_direct_history_projection():
    ss = SimpleNamespace(
        n_k_cmb=184, k_axis_transfer=jnp.geomspace(1.0e-5, 0.45, 256), k_pivot=0.05
    )
    t = jnp.linspace(0.01, 1.0, 500)
    chi = 1.0 - t[:-1]
    cell = jnp.linspace(0.002, 0.003, len(chi))
    raw = np.random.default_rng(541).normal(size=(1, 2, 200, 500, 5))
    raw[:, :, 184:] = np.nan
    raw[:, :, :, -1] = np.nan
    raw[..., 4] = np.nan
    p = {"A_s": jnp.asarray([2.1e-9, 2.0e-9]), "n_s": jnp.asarray([0.96, 0.97])}
    inputs = Clock(jnp.ones(2)), p
    times = jnp.stack((t, t))[None]
    f = data_for_projection(ss, chi, cell)
    y, s, w = f(jnp.asarray(raw), times, inputs)
    np.testing.assert_array_equal(s, jnp.ones(2))
    v = raw[0, :, :184, :-1, :4].transpose(0, 3, 2, 1) * np.asarray(cell)[None, None, :, None]
    np.testing.assert_allclose(y, v, rtol=4e-14, atol=1.0e-16)
    ref = wave_sum.weights(ss, jnp.ones(2), None, p, None, 128)
    np.testing.assert_allclose(w, ref, rtol=32 * np.finfo(float).eps, atol=1.0e-30)
    with pytest.raises(ValueError, match="observer"):
        f(jnp.asarray(raw[:, :, :184]), times, inputs)
