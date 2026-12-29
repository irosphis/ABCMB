"""Check the ODE, clock change, Hermite slopes and moving event derivative."""

import cmath
from types import FunctionType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .compact import reduced_rhs
from .frozen import layout
from .radiation_time import PIVOT, coordinate, reparameterize, transform


def complex_math(fn):
    return FunctionType(fn.__code__, {**fn.__globals__, "math": cmath})


@pytest.mark.parametrize("degree", [None, 37, 49])
@pytest.mark.parametrize("phase,tag", [(0, None), (0, "early"), (1, "early"), (2, 2), (3, 3)])
def test_fixed_parameter_clock(phase, tag, degree):
    rng = np.random.default_rng(288 + phase)
    block = None if tag is None else layout(tag, True, True)
    n = 103 if block is None else len(block.active)
    nf = 0 if block is None else len(block.frozen)
    x = -16.0 + phase * 4.5
    wave = 0.09
    p = (wave, phase, -0.9, 0.08, 0.12, 0.01, 0.02, 0.3, 19.0, *rng.normal(size=nf))
    u = np.array([5.0, 4.0, -0.3, 0.11, -1.3, 0.005, 0.17, 0.22])
    y = np.eye(n)
    cb = reduced_rhs(True) if block is None else block.rhs
    test = complex_math(reparameterize(cb, degree=degree))
    ref = complex_math(cb)
    x = x + 1.0e-20j
    # Include the time variation of both the scalar RHS and its multiplier.
    s = cmath.asinh(cmath.exp(x) / PIVOT)
    rate = cmath.sqrt(1.0 + (PIVOT * cmath.exp(-x)) ** 2)
    u = u + 1.0e-20j * rng.normal(size=u.shape)
    y = y + 1.0e-20j * rng.normal(size=y.shape)
    result = np.asarray([test(row, s, p, u) for row in y])
    control = np.asarray([ref(row, x, p, u) for row in y]) * rate
    np.testing.assert_allclose(result.real, control.real, rtol=5e-13, atol=1e-13)
    np.testing.assert_allclose(result.imag, control.imag, rtol=5e-13, atol=1e-31)


def test_hermite_chart():
    x = jnp.linspace(-18.0, 0.0, 129)
    _, ds = jax.jvp(coordinate, (x,), (jnp.ones_like(x),))
    data = jnp.stack((x, jnp.sin(x), x**2, jnp.cos(x), 2 * x), -1)
    table = jnp.tile(data[None, :, None, :], (2, 1, 5, 1))
    transformed = transform(table)
    np.testing.assert_array_equal(table[..., 1:3], transformed[..., 1:3])
    np.testing.assert_allclose(
        transformed[..., 3:] * ds[None, :, None, None], table[..., 3:], rtol=2e-6
    )
    np.testing.assert_allclose(transformed[1, :, 3, 0], coordinate(x), rtol=1.0e-6)
    # The same coordinate-independent product appears on both sides of a switch.
    np.testing.assert_allclose(ds / jnp.tanh(coordinate(x)), 1.0, rtol=2e-6)


@pytest.mark.parametrize("degree,dtype,rtol", [(37, np.float32, 1.8e-6), (49, np.float64, 3.5e-15)])
def test_cuda_polynomial(degree, dtype, rtol):
    from .hierarchy import compile_callback
    from .radiation_time import sinh_expression

    src = f"def sinh_p{degree}(t):\n    _s2=t*t\n    return {sinh_expression(degree)}\n"
    fn = compile_callback(f"sinh_p{degree}", src)
    x = np.linspace(0.0, 11.0, 8193, dtype=dtype)
    z = x.astype(np.float64)
    v = fn(x)
    assert v.dtype == dtype
    np.testing.assert_allclose(v, np.sinh(z), rtol=rtol, atol=0.0)
    # The two symbolic time derivatives are required by the Rosenbrock tangents.
    derivative = fn(z + 1.0e-20j).imag / 1.0e-20
    np.testing.assert_allclose(derivative, np.cosh(z), rtol=rtol)
    p = fn(np.polynomial.Polynomial([0.0, 1.0]))
    np.testing.assert_allclose(p.deriv(2)(z), np.sinh(z), rtol=rtol, atol=0.0)
    assert np.all(np.diff(v) > 0)


def test_log_horizon():
    from .radiation_time import EQUALITY

    x = jnp.linspace(-20.0, 0.0, 2049)
    t = coordinate(x, "horizon")
    r = jnp.exp(t)
    dxdt = 2 * (1 + r) / (2 + r)
    np.testing.assert_allclose(jnp.log(EQUALITY * r * (r + 2)), x, rtol=2.0e-6, atol=3.0e-6)
    assert jnp.all((dxdt >= 1.0) & (dxdt <= 2.0))
    table = jnp.stack((x, jnp.sin(x), jnp.cos(x)), axis=-1)[None, :, None, :]
    scaled = transform(table, "horizon")
    np.testing.assert_allclose(scaled[0, :, 0, 2], jnp.cos(x) * dxdt, rtol=2.0e-6)
    cb = layout("early", True, True).rhs
    test = complex_math(reparameterize(cb, axis="horizon"))
    ref = complex_math(cb)
    y = np.arange(100) * 0.01
    p = (0.09, 0.0, -1.0, 0.08, 0.12, 0.01, 0.02, 0.3, 19.0, 1.0, 2.0, 3.0)
    u = (5.0, 4.0, -0.3, 0.11, -1.3, 0.005, 0.17, 0.22)
    for s in (-11.0, -4.0, 0.0, 2.5):
        s += 1.0e-20j
        v = cmath.exp(s)
        physical = cmath.log(EQUALITY * v * (v + 2.0))
        a = np.asarray(test(y, s, p, u))
        b = np.asarray(ref(y, physical, p, u)) * 2.0 * (v + 1.0) / (v + 2.0)
        np.testing.assert_allclose(a.real, b.real, rtol=1.0e-12)
        np.testing.assert_allclose(a.imag, b.imag, rtol=2.0e-12, atol=1.0e-29)
