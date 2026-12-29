"""Exercise every stage on a nonautonomous linear system without a GPU."""

from types import SimpleNamespace

import numpy as np

from . import rolled


def test_shared_body(monkeypatch):
    from modax import _target, _precision

    const = SimpleNamespace(array_like=lambda x: x)
    monkeypatch.setattr(_target, "cuda", SimpleNamespace(jit=lambda **k: lambda f: f, const=const))
    # Deliberately distinct nonzero coefficients expose off-by-one accesses.
    n, size = 3, 6
    dt = 0.18
    t = 0.37
    base = np.arange(6, dtype=float) + 0.2
    dT = np.arange(6, dtype=float) - 0.24
    times = np.r_[np.arange(5) * 0.15, 1.0, 1.0, 1.0].astype(_precision.REAL_NP)
    d = np.array([1.2, 0.3, -0.12, 0.06, 0.04, 0.0, 0.0, 0.0], dtype=_precision.REAL_NP)
    a = [tuple(np.arange(1, s + 1, dtype=_precision.REAL_NP) * 0.012) for s in range(1, 6)]
    c = [tuple(np.arange(1, s + 1, dtype=_precision.REAL_NP) * 0.009) for s in range(8)]

    def write(u, at, p, r, *args):
        r[:] = u * 1.4 + 0.2 * at

    def solve(lu, ipiv, b, k, s, w, *args):
        k[s, :n] = 0.1 * b
        k[s, n:] = 0.1 * (w[n:] - 0.1 * k[s, :n])

    fn = rolled.build(n, size, np.float64, write, solve, times, a, c, d)
    got = np.empty((8, size))
    fn(
        np.zeros_like(base),
        None,
        None,
        np.empty(n),
        got,
        np.empty(size),
        dT,
        base,
        None,
        t,
        dt,
        1 / dt,
        None,
        None,
        None,
    )

    expected = np.empty_like(got)
    u = base.copy()
    for s in range(8):
        if 0 < s < 6:
            u = base + np.array(a[s - 1]) @ expected[:s]
        if s >= 6:
            u = u + expected[s - 1]
        w = 1.4 * u + 0.2 * (t + float(times[s]) * dt) + dt * float(d[s]) * dT
        if s:
            w = w + (np.array(c[s]) @ expected[:s]) / dt
        expected[s, :n] = 0.1 * w[:n]
        expected[s, n:] = 0.1 * (w[n:] - 0.1 * expected[s, :n])
    np.testing.assert_allclose(got, expected, rtol=2e-14, atol=2e-14)
