"""Check distance scaling, interpolation and derivatives of the research projection."""

import jax
import jax.numpy as jnp
import numpy as np

from research.planck.hmc.projection.operator_table import transform


def test_moving_sources_and_stencil_derivative():
    k = jnp.linspace(0.02, 0.3, 19)
    ref = jnp.linspace(12., 0.5, 13)
    measure = jnp.linspace(0.8, 1.1, len(ref))
    amps = jnp.arange(1., 5.)[:, None, None]

    def evaluate(s):
        # The second axis of the unprojected sources runs from early to late.
        chi = s * ref + 0.01 * (s - 1) * (ref - ref[0])**2
        channels = amps * (chi[:, None]**2 + k[None, :]**3)
        return transform(channels, chi, k, ref, measure)

    def analytic(s):
        return amps * ((s * ref)**2 + (k[:, None] / s)**3) * s * measure, k / s

    for s in [1., 0.9987, 1.0013]:
        expected = jax.jvp(analytic, (s,), (1.,))
        actual = jax.jvp(evaluate, (s,), (1.,))
        for obs, exp in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            np.testing.assert_allclose(obs, exp, rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(actual[0][1][:, None] * s * ref, k[:, None] * ref)
        step = 2.e-6
        diff = (evaluate(s + step)[0] - evaluate(s - step)[0]) / (2 * step)
        np.testing.assert_allclose(actual[1][0], diff, rtol=5e-8, atol=5e-8)
