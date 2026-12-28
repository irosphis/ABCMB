"""Check the two HyRex scheduling policies with different stopping times."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.model_helpers import _recomb_mapped, _recomb_vmapped
from abcmb.utils.batching import jvp_stage


def test_mapped_recombination_independent_stops_and_directions():
    def model(args):
        x, p = args
        def step(z):
            return z[0]+1, z[1]*p["growth"]+x

        return jax.lax.while_loop(lambda z: z[0] < p["steps"], step, (0, x))[1]

    x = jnp.array([1., 3., 4.])
    params = dict(steps=jnp.array([1., 5., 2.]), growth=jnp.array([0.8, 0.6, 1.2]))
    dx = jnp.eye(3)
    dp = dict(steps=jnp.zeros_like(dx), growth=dx[::-1])
    results = []
    for method in (_recomb_vmapped, _recomb_mapped):
        results.append(jvp_stage(eqx.Partial(method, model), (x, params), (dx, dp)))
    for a, b in zip(*results, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
