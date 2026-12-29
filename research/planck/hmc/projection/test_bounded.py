"""Memory scheduling should preserve the radial and Limber maps and their derivatives."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from abcmb.spectrum import SpectrumSolver

from . import lens_map, shared_sky


@pytest.mark.parametrize("radials", [2, 3])
def test_stream_unequal_panels_and_pullback(radials):
    rng = np.random.default_rng(281)
    k = jnp.geomspace(0.01, 0.3, 24)
    blocks = ((0, 8, 0, 5, 4), (8, 16, 2, 6, 7), (16, 24, 3, 7, 7))
    ss = SimpleNamespace(
        k_axis_transfer=k,
        k_node_matrix=jnp.asarray(rng.normal(size=(24, 7))),
        scale_pol=0.81,
        lensing_ells_indices=jnp.arange(7),
    )
    grids = tuple(jnp.asarray(rng.normal(size=(8, n, radials, 15))) for *_, n in blocks)
    cache = shared_sky.Reference(jnp.linspace(250.0, 10.0, 15), jnp.ones(15), grids)
    v = jnp.asarray(rng.normal(size=(5, 2, 4, 15, 7)))
    scale = jnp.array([0.999, 1.005])
    dscale = jnp.asarray(rng.normal(size=(4, 2)))

    def evaluate(bounded):
        schedule = shared_sky.Schedule(tile=8, radials=radials, bounded=bounded)

        def run(inputs, ratio, tangent):
            return shared_sky.apply(ss, cache, blocks, schedule, inputs, ratio, tangent)

        @jax.jit
        def check(values, s, ds):
            all_columns = run(values, s, ds)
            primal, pb = jax.vjp(lambda x, r: run(x, r, None), values[:1], s)
            return all_columns, primal, pb(jnp.ones_like(primal))

        return jax.tree.leaves(check(v, scale, dscale))

    for ref, trial in zip(evaluate(False), evaluate(True), strict=True):
        np.testing.assert_allclose(ref, trial, rtol=1.0e-10, atol=2.0e-10)


class TestLens:
    lensing_Cl = SpectrumSolver.lensing_Cl
    n_lna_lensing = 57

    def lensing_power_spectrum(self, k, at, pt, bg, params):
        return pt * jnp.exp(at) / (1 + k**2)


def test_limber_keeps_moving_start_observer_and_partial_last_block():
    def sky(params, bounded):
        b = SimpleNamespace(
            lna_rec=params[0],
            tau0=1.0,
            tau=jnp.exp,
            aH=lambda t, p: p * jnp.exp(-t),
        )
        return lens_map.potential(
            TestLens(), jnp.arange(2, 59), params[1], b, params[2], bounded=bounded
        )

    primals = (jnp.asarray([-7.0, 2.0e-8, 0.7]),)
    directions = (jnp.asarray([0.51, -0.12, 2.1]),)
    a, b = (jax.jvp(lambda x: sky(x, opt), primals, directions) for opt in (False, True))
    for ref, trial in zip(a, b, strict=True):
        np.testing.assert_allclose(ref, trial, rtol=2.0e-13, atol=1.0e-21)
