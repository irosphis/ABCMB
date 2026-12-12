"""Outer jit with the default fixed-iteration perturbation solver."""
import sys
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))
from abcmb.main import Model
from abcmb.utils.fixediter_kvaerno5 import FixedIterKvaerno5


def test_chord_loop():
    """Rolling the iterations must preserve both the solution and the last correction."""
    term = diffrax.ODETerm(lambda t, y, k: -k * (1. + t) * y)
    y = jnp.array([1., 2.])

    def step(k, roll):
        solver = FixedIterKvaerno5(structure=((0, 1), ()), roll_chord=roll)
        state = solver.init(term, 0., .4, y, k)
        value, error, *_ = solver.step(term, 0., .4, y, k, state, False)
        return jnp.stack((value, error))

    def evaluate(roll):
        return jax.jvp(lambda k: step(k, roll), (2.,), (1.,))

    np.testing.assert_allclose(evaluate(True), evaluate(False), rtol=1.e-10, atol=1.e-13)


def test_outer_jit():
    model = Model(l_max=64, k_max=.05, k_step_super=.035, k_step_sub=.38, lensing=False)
    with pytest.raises(ValueError, match="reference cosmology"):
        model.prepare_jit([])
    prepared = model.prepare_jit([{"h": .67}, {"h": .68}])
    assert model.PE.jac_structure is None
    assert prepared.PE.jac_structure is not None

    @jax.jit
    def tt(amplitude):
        return prepared.run_one_cosmology({"A_s": amplitude}).ClTT

    # The unlensed spectra are linear in A_s. Use the same executable twice.
    compiled = tt.lower(jnp.array(2.e-9)).compile()
    first = compiled(jnp.array(2.e-9))
    second = compiled(jnp.array(3.e-9))
    assert jnp.isfinite(first).all() and jnp.any(first != 0)
    np.testing.assert_allclose(second, 1.5 * first, rtol=1.e-10, atol=0.)

    # Tracing catches both a host-side structure probe and tangent-dependent
    # indexing without compiling another pair of perturbation solves in CI.
    @jax.jit
    def batched(h):
        return prepared.run_parallel_cosmologies([{"h": h}], shard=False).ClTT

    @jax.jit
    def tangent(h, direction):
        p = prepared.add_derived_parameters({"h": h})
        out = prepared.run_parallel_cosmologies_jvp([p], [{"A_s": direction}], shard=False)
        return out.ClTT_batched_dot

    assert jax.eval_shape(batched, .67).shape == (1, *first.shape)
    assert jax.eval_shape(tangent, .67, 1.).shape == (1, 1, *first.shape)
