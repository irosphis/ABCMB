"""Check the early matrix response including motion of the frozen inputs."""

import ast
import cmath
from types import FunctionType

import numpy as np
import pytest

from . import coupling
from .frozen import layout


def test_selection():
    from modax._generated import plan_system
    from .reader import _specialization
    from .affine import extract

    args = (1, True, False, "fp32", True, "early", True)
    system, opts = _specialization(*args)
    control, _ = _specialization(*args, nested_control=True)
    assert coupling.eligible(plan_system(system, 22, opts.spec))
    assert not coupling.eligible(plan_system(control, 22, opts.spec))
    assert extract(system.rhs)[0] == extract(control.rhs)[0]
    assert system.rhs.__code__.co_code == control.rhs.__code__.co_code
    for phase in (None, 2, 3):
        s, o = _specialization(1, True, False, "fp32", True, phase, True)
        assert not coupling.eligible(plan_system(s, 2 * o.spec.n_params, o.spec))


def with_complex_math(fn):
    return FunctionType(fn.__code__, {**fn.__globals__, "math": cmath})


@pytest.mark.parametrize("gate", [0, 1])
@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("k", [1.2e-5, 0.096, 1.1])
def test_fixed_increment(k, gate, split):
    coeff, action = coupling.operators(split)
    fields = with_complex_math(coeff)
    rhs = with_complex_math(layout("early", True, split).rhs)
    y = np.random.default_rng(904 + gate)
    p = np.array([k, gate, 0.0, 0.08, 0.12, 0.01, 0.02, 0.3, 19.0, 0.9, -0.1])
    u = np.array([5.0, 4.0, -0.3, 0.11, -1.3, 0.005, 0.17, 0.22])
    dp = np.r_[np.zeros(3), y.normal(size=8)]
    eps = 1.0e-24
    arg1, arg2 = p + 1j * eps * dp, u + 1j * eps * y.normal(size=8)
    zero = np.zeros(100)
    du = np.imag(fields(zero, -5.4, arg1, arg2)) / eps
    # Every stage sees a different increment. The derivative of the
    # intercept cancels even for nonzero frozen-state directions.
    for step in y.normal(size=(8, 100)):
        expected = (
            np.imag(rhs(step, -5.4, arg1, arg2)) - np.imag(rhs(zero, -5.4, arg1, arg2))
        ) / eps
        np.testing.assert_allclose(action(step, p, du), expected, rtol=5e-13, atol=5e-12)


@pytest.mark.parametrize(
    "expr", ["u[3]*u[5]", "y[3]+u[1]", "p[0]/u[2]", "u[2] if u[0] else u[3]", "u[50]", "p[9]"]
)
def test_outside_linear_span(expr):
    with pytest.raises(ValueError):
        coupling._degree(ast.parse(expr, mode="eval").body, {})
