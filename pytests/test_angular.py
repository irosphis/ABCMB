"""Check Wigner factor reuse against ABCMB's three original recurrences."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from abcmb.spectrum import SpectrumSolver
from research.planck.hmc.projection.angular import correlate, geometry


@pytest.mark.parametrize("block", [16, 40])
def test_angular_value_and_jvp(block):
    top, nout = 87, 64
    mu, w = np.polynomial.legendre.leggauss(top+70)
    ell = jnp.arange(2, top+1)
    ss = SimpleNamespace(
        lensing_mus=jnp.asarray(np.r_[mu, 1.]), lensing_ws=jnp.asarray(np.r_[w, 0.]),
        l_top=top, lensing_ells=ell, ells=ell[:nout],
        lensing_Cl=lambda ell, pp, bg, params: pp,
    )
    geom = geometry(ss, block)
    raw = (1.+jnp.sin(ell[None, :]*jnp.array([.03, .05, .07])[:, None]))/(ell*(ell+1))
    pp = 4.e-4/(ell*(ell+1))**2
    rng = np.random.default_rng(444)
    delta = raw*rng.normal(size=raw.shape), pp*rng.normal(size=pp.shape)

    def original(u, p):
        return jnp.stack(SpectrumSolver.lensed_Cls(ss, ell, *u, p, None, None))

    def cached(u, p):
        return jnp.stack(correlate(geom, u, p, nout))

    control = jax.jvp(original, (raw, pp), delta)
    trial = jax.jvp(cached, (raw, pp), delta)
    for a, b in zip(trial, control, strict=True):
        np.testing.assert_allclose(a, b, rtol=2.e-10, atol=1.e-14)
