"""Compare two radial JVP rules with independent spherical Bessel values inside the tables."""

import inspect
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils import bessel
from scipy.special import spherical_jn


def reference(ell, x):
    # Differentiate j_l'' using the forward recurrence for adjacent orders.
    values = [spherical_jn(ell + i, x) for i in range(3)]
    dots = [spherical_jn(ell + i, x, derivative=True) for i in range(3)]
    a, b = ell * (ell - 1), 2 * ell + 1
    j2 = a * values[0] / x**2 - b * values[1] / x + values[2]
    j3 = (
        a * (dots[0] / x**2 - 2 * values[0] / x**3) - b * (dots[1] / x - values[1] / x**2) + dots[2]
    )
    return np.array([dots[0], j2, (3 * j3 + dots[0]) / 2])


def run():
    wrapped = bessel._phi_all
    direct = inspect.unwrap(wrapped)
    assert direct is not wrapped

    @jax.jit
    def measure(x, ell, limits, columns):
        def call(f):
            return jax.jvp(lambda z: f(z, ell, limits, columns), (x,), (jnp.ones_like(x),))

        a, u = call(wrapped)
        b, v = call(direct)
        return a, b, u, v

    rng = np.random.default_rng(40381)
    grid = (bessel.xphi0_tab, bessel.xphi1_tab, bessel.xphi2_tab)
    tables = (bessel.phi0_tab, bessel.phi1_tab, bessel.phi2_tab)
    rows = []
    for idx, ell in enumerate(np.asarray(bessel.bessel_l_tab).ravel()):
        if not 2 <= ell <= 64:
            continue
        ell = int(ell)
        limits = tuple(edge for col in grid for edge in (col[0, idx], col[-1, idx]))
        lo = max(float(ell) / 2, max(float(g[2, idx]) for g in grid))
        hi = min(float(ell + 50), min(float(g[-3, idx]) for g in grid))
        assert lo < hi
        x = rng.uniform(lo, hi, size=2048)
        cols = tuple(t[:, idx] for t in tables)
        a, b, u, v = map(np.asarray, measure(x, float(ell), limits, cols))
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
        ref = reference(ell, x)
        rel = lambda q: (np.linalg.norm(q - ref, axis=1) / np.linalg.norm(ref, axis=1)).tolist()
        rows.append(dict(ell=ell, x_range=[lo, hi], custom=rel(u), direct=rel(v)))
    assert len(rows) > 1
    print("multipoles", len(rows))
    for name in ["custom", "direct"]:
        err = np.array([row[name] for row in rows])
        print(name, "median", np.median(err, axis=0), "max", err.max(axis=0))
    Path("radial.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
