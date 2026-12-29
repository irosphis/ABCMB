"""Test the exact pre-fluid change of variables and event-time reconstruction."""

import cmath
from types import FunctionType

import jax.numpy as jnp
import numpy as np
import pytest

from .frozen import layout
from .growth import RADIATION_RATE, basis, condition, scale
from .radiation_time import PIVOT, reparameterize


def analytic(fn):
    return FunctionType(fn.__code__, {**fn.__globals__, "math": cmath})


@pytest.mark.parametrize("phase", [0, 1])
@pytest.mark.parametrize("wave,x", [(4.34, -17.17), (0.23, -12.0), (0.002, -9.0), (7.0e-6, -9.9)])
def test_full_operator(phase, wave, x):
    rng = np.random.default_rng(400 + phase)
    spec = layout("early", True, True)
    src = analytic(spec.rhs)
    g = condition(spec.rhs)
    shifted = analytic(g)
    clock = analytic(reparameterize(g))
    assert spec.active == tuple(range(100))
    assert spec.frozen and len(spec.frozen) <= 3
    # Include arbitrary nonzero frozen values, the time derivative, all
    # active columns, and the supplied coefficient and parameter tangents.
    p = np.array(
        [wave, phase, -1.0, 0.08, 0.12, 0.01, 0.02, 0.3, 19.0, *rng.normal(size=len(spec.frozen))],
        dtype=complex,
    )
    p[3:] += 1e-20j * rng.normal(size=len(p) - 3)
    u = np.array([5.0, 4.0, -0.3, 0.11, -1.3, 0.005, 0.17, 0.22]) + 1.0e-20j * rng.normal(size=8)
    t = x + 1.0e-20j
    S = cmath.asinh(cmath.exp(t) / PIVOT)
    D = 1.0 + (RADIATION_RATE / wave) ** 2 * cmath.exp(-2.0 * t)
    m = np.array([1.0] + [D] * 99)
    dm = np.array([0.0] + [-2.0 * (D - 1.0)] * 99)
    # Dense realistic and basis inputs exercise the masked Jacobian and cancellation.
    rows = np.concatenate((np.eye(100), rng.normal(size=(4, 100))))
    rows = rows + 1.0e-20j * rng.normal(size=rows.shape)
    ref = np.array([np.array(src(y, t, p, u)) * m + y * dm for y in rows])
    got = np.array([shifted(y * m, t, p, u) for y in rows])
    remap = np.array([np.asarray(clock(y * m, S, p, u)) * np.tanh(S) for y in rows])
    for a in (got, remap):
        for b, c in ((a.real, ref.real), (a.imag * 1.0e20, ref.imag * 1.0e20)):
            err = np.linalg.norm(b - c, axis=0)
            assert (err / np.maximum(np.linalg.norm(c, axis=0), 1.0)).max() < 2.0e-12


def test_round_trip():
    k = jnp.array([7.0e-6, 0.06, 4.34])[None, :, None]
    t = jnp.linspace(-11.0, 0.0, 16)[None, None, :]
    d = scale(t, k)
    v = jnp.asarray(np.random.default_rng(297).normal(size=(5, 1, 3, 16, 25)))
    z = basis(v, d)
    np.testing.assert_array_equal(v[..., 0], z[..., 0])
    np.testing.assert_allclose(basis(z, d, undo=True), v, rtol=3.0e-7)
    with pytest.raises(ValueError):
        basis(v, d[..., :-1])
