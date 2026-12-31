"""Check the specialized Kvaerno3 step across scalar and coupled event histories."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import thermal_lu, thermal_stages
from .test_thermal_dense import integrate


@pytest.mark.parametrize("vector", [False, True])
def test_stage_events_and_jvp(vector):
    def run(factory):
        def f(a):
            return integrate(a, vector, False, factory)

        x = jnp.array([0.65, 1.4])
        return jax.jit(lambda z: jax.jvp(jax.vmap(f), (z,), (jnp.ones_like(z),)))(x)

    native, candidate = run(thermal_lu.method), run(thermal_stages.method)
    live = np.isfinite(native[0][0])
    assert live.any() and (~live).any() and (live[0] != live[1]).any()
    for raw, new in zip(jax.tree.leaves(native), jax.tree.leaves(candidate), strict=True):
        np.testing.assert_array_equal(np.isinf(raw), np.isinf(new))
        np.testing.assert_allclose(raw[live], new[live], rtol=2.0e-12, atol=1.0e-13)
