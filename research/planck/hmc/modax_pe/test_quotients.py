"""Check equivalent scalar expressions and the derivative probe's observation model."""

import cmath
from types import FunctionType

import numpy as np
import pytest

from .compact import reduced_rhs
from .frozen import layout
from .hierarchy import N, build


def evaluate(fn, y, t, p, u):
    f = FunctionType(fn.__code__, {**fn.__globals__, "math": cmath})
    return np.stack(np.broadcast_arrays(*f(tuple(y), t, tuple(p), tuple(u))))


def test_equation_and_complex_derivatives():
    rng = np.random.default_rng(20261228)
    eps = 1e-20

    def perturbed(value):
        v = np.asarray(value)
        return v + 1j * eps * rng.normal(size=v.shape)

    def compare(left, right):
        for a, b in ((left.real, right.real), (left.imag / eps, right.imag / eps)):
            np.testing.assert_allclose(a, b, atol=1.0e-12, rtol=2.0e-12)

    y = perturbed(np.eye(N))
    for compact in (False, True):
        if compact:
            old, new = reduced_rhs(), reduced_rhs(True)
        else:
            (old, m), (new, n) = build(), build(True)
            np.testing.assert_array_equal(m, n)
        for phase in range(4):
            a = layout(phase, compact)
            b = layout(phase, compact, True)
            assert (a.active, a.frozen) == (b.active, b.frozen)
            np.testing.assert_array_equal(a.pattern, b.pattern)
            for k, t in [(7.0e-6, -10.0), (0.00867, -10.93), (4.3, -17.18), (0.15, -0.07)]:
                p = (k, phase, -0.25)
                if compact:
                    u = perturbed([4.0, 2.0, -1.0, 3.0e-6, -1.25, 3.2, 0.2, 0.3])
                    p = (*p, *perturbed([2.5e-9, 1.3e-8, 2.7e-12, 1.9e-12, 2.1e-13, 356.0]))
                else:
                    u = perturbed(rng.normal(size=60))
                t = t + 1j * eps
                before = evaluate(old, y, t, p, u)
                after = evaluate(new, y, t, p, u)
                compare(before, after)
                args = (*p, *y[list(a.frozen)])
                z = y[list(a.active)]
                compare(before[list(a.active)], evaluate(b.rhs, z, t, args, u))


def test_underflow_mask_and_zero_derivatives():
    pytest.importorskip("modax")
    from .quotient_probe import analyze, arguments

    t = np.array([[-10.0, -10.89, -10.93, -17.0]])
    k = np.array([7.0e-6, 0.00841, 0.0087, 4.3])
    q, y, p, s = arguments(k, t)
    density = s[:, 3] * np.exp(-2 * q[:, 0].astype(float))
    metric = s[:, 0] / p[:, 0].astype(float) ** 2
    dt = -2 * density
    z = np.zeros_like(dt)
    out = np.stack([density, metric, density, metric, dt, z, dt, z], axis=1)
    out[2:, 4] = np.nan
    out[0, 5] = np.inf
    report = analyze(q, p, s, out)
    assert report["points"] == 4 and report["mask_mismatches"] == [0, 0]
    assert report["predicted_underflow"] == [2, 1]
    assert report["first_valid"] == 4 and report["second_valid"] == 1
    assert report["rewritten_valid"] == 4
    assert max(report["max_relative_over_finite_or_absolute_for_zero"]) == 0.0
