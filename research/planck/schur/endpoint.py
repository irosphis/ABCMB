"""Probe the E-transfer quadrupole kernel, including its first interpolation cell."""

import inspect
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils import bessel
from isolate import series_phi0
from scipy.special import spherical_jn


def run():
    idx = int(np.flatnonzero(np.asarray(bessel.bessel_l_tab) == 2)[0])
    grids = (bessel.xphi0_tab, bessel.xphi1_tab, bessel.xphi2_tab)
    cols = tuple(t[:, idx] for t in (bessel.phi0_tab, bessel.phi1_tab, bessel.phi2_tab))
    limits = tuple(edge for grid in grids for edge in (grid[0, idx], grid[-1, idx]))
    delta = float((limits[1] - limits[0]) / (cols[0].size - 1))
    assert limits[0] == 0
    u = jnp.array([1e-4, 1e-3, 1e-2, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0, 1.01, 1.5])
    x = delta * u
    ref = spherical_jn(2, np.asarray(x)) / np.asarray(x) ** 2
    dot = -spherical_jn(3, np.asarray(x)) / np.asarray(x) ** 2

    def eps(fn):
        def f(z):
            return fn(z) / z**2

        return jax.jvp(f, (x,), (jnp.ones_like(x),))

    custom, custom_dot = eps(lambda z: bessel._phi_all(z, 2.0, limits, cols)[0])
    direct, direct_dot = eps(lambda z: inspect.unwrap(bessel._phi_all)(z, 2.0, limits, cols)[0])
    series, series_dot = eps(series_phi0)
    np.testing.assert_array_equal(custom, direct)
    np.testing.assert_allclose(series, ref, rtol=2e-13)
    np.testing.assert_allclose(series_dot, dot, atol=1e-10)
    print(
        "width",
        delta,
        "max absolute series errors",
        np.max(abs(series - ref)),
        np.max(abs(series_dot - dot)),
    )
    print("x/dx, kernel/true, JVP, direct, true")
    for row in np.stack([u, custom / ref, custom_dot, direct_dot, dot]).T[2:8]:
        print(*row)
    data = dict(
        delta=delta,
        fraction=u,
        table=custom,
        reference=ref,
        series=series,
        custom_dot=custom_dot,
        direct_dot=direct_dot,
        series_dot=series_dot,
        reference_dot=dot,
    )
    Path("endpoint.json").write_text(
        json.dumps({k: np.asarray(v).tolist() for k, v in data.items()}, allow_nan=False, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    run()
