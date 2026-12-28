"""Check rate values and derivatives without running a full recombination solve."""

import jax
import jax.numpy as jnp
import numpy as np

from hyrex.hydrogen import hydrogen_model
from hyrex.recomb_functions import effective_coefficients
from research.planck.hmc.atomic_rates import Hydrogen, rates


def both_derivatives(fn, x):
    return jax.jit(jax.vmap(lambda v: (fn(v), jax.jacfwd(fn)(v))))(x)


def compare(fn, candidate, x, rtol, atol):
    a, da = both_derivatives(fn, x)
    b, db = both_derivatives(candidate, x)
    for u, v in ((a, b), (da, db)):
        assert np.isfinite(u).all() and np.isfinite(v).all()
        np.testing.assert_allclose(v, u, rtol=rtol, atol=atol)


def test_tabulated_rates_between_knots_and_outside_domain():
    def original(z):
        t, q = jnp.exp(z)
        a = effective_coefficients(t, t*q, 1.e-12, 100., .8)
        return jnp.log(a[jnp.array([0, 1, 2, 3, 6])])

    def specialized(z):
        t, q = jnp.exp(z)
        return jnp.log(jnp.stack(rates(t, t*q)))

    x = np.random.default_rng(835).uniform([.075, .045], [.474, 1.2], size=(96, 2))
    compare(original, specialized, jnp.log(x), 5.e-11, 5.e-11)


def test_hydrogen_solve_and_swift_correction():
    native, fast = (cls(None, None, 0., -8., 1400.) for cls in (hydrogen_model, Hydrogen))
    rng = np.random.default_rng(442)
    x = jnp.asarray(rng.uniform([.0003, .12, .903, 1.e-14, 10., -.02],
                                [.999, .37, .999999, 1.e-13, 650., .1], size=(192, 6)))

    def rate(model):
        def solve(z):
            xe, tr, ratio, h, nh, delta = jnp.exp(z)
            return model.dxe_dlna_twophoton(xe, tr, tr*ratio, h, nh, delta-1.)
        return solve

    compare(rate(native), rate(fast), jnp.log(x.at[:, -1].add(1.)), 3.e-8, 2.e-7)

    def correction(model):
        def solve(z):
            tr, ob, ocb, y, n = z
            p = dict(omega_b=ob, omega_cb=ocb, YHe=y, Neff=n)
            return model.get_current_correction_func(tr, (None, p))
        return solve

    z = rng.uniform([.02, .018, .125, .235, 2.6], [.46, .026, .165, .26, 3.4], size=(128, 5))
    compare(correction(native), correction(fast), jnp.asarray(z), 2.e-11, 3.e-12)
