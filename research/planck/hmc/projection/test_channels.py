"""Check algebra, shared nodes and derivatives without a Boltzmann solve."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from abcmb.spectrum import SpectrumSolver
from abcmb.utils.knodes import KSets
from scipy.interpolate import CubicSpline

from .channels import expand, panels, source
from .lens_map import hermite


def example():
    ksets = KSets(((0.02, 0.1, 5, "lin"), (0.1, 0.5, 6, "log"), (0.5, 1.0, 7, "lin")))
    waves = np.sort(np.append(np.geomspace(0.02, 1.0, 44), [0.1, 0.5]))
    matrix = jnp.asarray(ksets.matrix(waves))
    return SimpleNamespace(
        ksets=ksets,
        k_node_matrix=matrix,
        n_k_cmb=matrix.shape[1],
        k_axis_transfer=jnp.asarray(waves),
        scale_sw=1.1,
        scale_isw=0.93,
        scale_dop=0.8,
        scale_pol=0.0,
        recomb_lna_grid=None,
    )


def test_exact_panels():
    ss = example()
    blocks = panels(ss)
    assert blocks[0][1] == np.searchsorted(np.array(ss.k_axis_transfer), 0.1, side="right")
    v = np.random.default_rng(5).normal(size=(4, 6, ss.n_k_cmb))
    np.testing.assert_allclose(
        expand(ss.k_node_matrix, v, blocks), v @ ss.k_node_matrix.T, rtol=2.0e-12, atol=1.0e-13
    )
    ss.k_node_matrix = ss.k_node_matrix.at[0, -1].set(1.0e-24)
    with pytest.raises(ValueError, match="drop"):
        panels(ss)


@pytest.mark.parametrize("pol", [0.0, 0.86])
def test_physical_source_algebra(pol):
    ss = example()
    ss.scale_pol = pol
    bg = SimpleNamespace(
        tau0=240.0,
        tau=lambda t: jnp.exp(t),
        visibility=lambda t, p: jnp.sin(p * t),
        visibility_prime=lambda t, p: p * jnp.cos(p * t),
        aH=lambda t, p: jnp.exp(p * t),
        aH_prime=lambda t, p: p * jnp.exp(p * t),
        expmkappa=lambda t: 1 + 0.1 * t,
    )
    projected = source(ss)

    def both(u, p):
        pt = SimpleNamespace(
            k=jnp.asarray(ss.ksets.nodes()),
            lna=jnp.linspace(-2.0, 0.0, u.shape[1]),
            species_perturbations={
                "Photon": dict(zip(("delta", "sigma", "G0", "G2"), u[:4], strict=True)),
                "Baryon": dict(theta=u[4]),
            },
            theta_b_prime=u[5],
            metric_eta=u[6],
            metric_eta_prime=u[7],
            metric_alpha=u[8],
            metric_alpha_prime=u[9],
        )
        vals, ah, tau, w, tau0 = SpectrumSolver._transfer_sources(ss, pt, bg, p)
        return (jnp.stack(vals) * (w / ah)[None, :, None], tau0 - tau), projected(ss, pt, bg, p)

    rng = np.random.default_rng(78)
    u = rng.normal(size=(10, 7, ss.n_k_cmb))
    for old, new in jax.jvp(
        both, (jnp.asarray(u), 0.7), (jnp.asarray(rng.normal(size=u.shape)), 0.4)
    ):
        for a, b in zip(old, new, strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-11, atol=1.0e-11)
        if pol == 0:
            assert np.all(np.asarray(new[0][2]) == 0) and np.any(np.asarray(new[0][3]))


def test_composed_not_a_knot_and_query_derivative():
    rng = np.random.default_rng(42)
    x = np.linspace(-7.0, -1.0, 60)
    q = np.concatenate((x, rng.uniform(x[0], x[-1], 200)))
    m = rng.normal(size=(60, 10))
    s = CubicSpline(x, m, axis=0)(x, 1)
    d, dd = rng.normal(size=(2, 10))
    u, du = jax.jvp(
        lambda q, v: hermite(jnp.asarray(x), jnp.asarray(m) @ v, jnp.asarray(s) @ v, q),
        (jnp.asarray(q), jnp.asarray(d)),
        (jnp.ones_like(q), jnp.asarray(dd)),
    )
    ref = CubicSpline(x, m @ d)
    np.testing.assert_allclose(u, ref(q), rtol=1.0e-11, atol=1.0e-11)
    np.testing.assert_allclose(
        du, ref(q, 1) + CubicSpline(x, m @ dd)(q), rtol=1.0e-11, atol=1.0e-11
    )
