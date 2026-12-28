"""Separate the scale-factor dependence of the ABCMB scalar perturbation equations.

All cosmology dependence is evaluated by JAX using ABCMB's background and species.
The device combines these fields with k and the active approximation at each stage.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import constants as cnst


FIELDS = (
    "TAU G GT OPACITY DRAG SOUND FREE0 FREE1 FREE2 "
    "H0 HB HC HG HR HM0 HM1 HM2 HF EB EG ER EM0 EM1 EM2 EF "
    "RSA_H RSA_HK RSA_TK RSA_D RSA_ETA "
    "M00 M01 M10 M11 M12 M21 M22 MH0 MH2 "
    "C00 C01 C10 C11 C12 C21 C22"
).split()
# The last seven entries represent one triplet per momentum bin.
COUNT = len(FIELDS) + 14
assert COUNT == 60
PAD = 64


@dataclass(frozen=True)
class Grid:
    """Uniform knots in log(a), padded for the six-point interpolation stencil."""
    rate: int = 512

    def __post_init__(self):
        if type(self.rate) is not int or not 32 <= self.rate <= 8192:
            raise ValueError("Expected 32 to 8192 samples per e-fold")

    @property
    def size(self):
        # Kvaerno5 has an internal c > 1, even for the last step.
        return 20*self.rate + int(np.ceil(.01*self.rate)) + 8

    def knots(self):
        return (jnp.arange(self.size, dtype=jnp.float64) - 3)/self.rate - 20.


def species(pe):
    def get(key):
        return pe.species_list[pe.species_dict[key]]
    return tuple(map(get, ("Baryon", "ColdDarkMatter", "Photon", "MasslessNeutrino",
                           "MassiveNeutrino")))


def background_fields(pe, t, bg, params):
    """Return 60 independent time-dependent coefficients at one time.

    H and E multiply the density and momentum terms entering h' and eta'.
    The correction block is stored in row order with structural zeros removed.
    """
    b, c, photon, radiation, m = species(pe)
    a = jnp.exp(t)
    hubble = bg.aH(t, params)
    g = 1./hubble
    tau = bg.tau(t)
    tc, tc_dot = jax.value_and_grad(lambda time: bg.tau_c(time, params))(t)
    cs2 = b.cs2(t, (bg, params, pe.species_list, pe.species_dict))
    rb, rc, rg, rr = (s.rho(t, params) for s in (b, c, photon, radiation))
    rho, pressure, pseudo = m.rho(t, params), m.P(t, params), m.pseudo_P(t, params)
    w = pressure/rho
    ca2 = w/(3.*(1.+w)) * (5. - pseudo/pressure)
    viscosity = 8.*w*ca2/(1.+w)
    drag = (4.*rg/3./rb)/tc*g

    temp = params["T_nu_massive"] * params["TCMB0"] / a
    x = params["m_nu_massive"]/temp
    q = m.q_3p
    weights = m.w_3p * (1. + jnp.exp(-q))
    eps = jnp.sqrt(q*q + x*x)
    pref = params["N_nu_massive"] * 4./jnp.pi**2 * temp**4 / cnst.hbar**3 / cnst.c**3
    densities = pref*weights*eps/(q*q)
    momenta = pref*weights/q
    shear = 2./3.*pref*weights/eps

    # G has the same units and normalization as get_metric_derivatives.
    grav = 4.*jnp.pi*cnst.G*a*a/cnst.c_Mpc_over_s**2
    h = 2.*g*g*grav
    e = g*grav
    scalar = (
        tau, g, g/tau, g/tc, drag, cs2*g, *(q/eps*g),
        2.*g*g, h*rb, h*rc, h*rg, h*rr, *(h*densities), h*rho,
        e*rb, e*(4./3.)*rg, e*(4./3.)*rr, *(e*momenta), e*(rho+pressure),
        # Photon RSA velocity = (RSA_H + RSA_HK/k^2) h' + RSA_TK theta_b/k^2
        #                     + RSA_D delta_b + RSA_ETA eta.
        -hubble/2., -3.*hubble**2*(1.+0.5*tc_dot/tc)/tc,
        -3.*hubble*(1.+tc_dot/tc)/tc, 3.*cs2/tc, 3./tc,
    )

    # Three-equation approximation. At a switch the original three bins
    # freeze, and only the corrections to their physical moments evolve.
    a00, a01 = -3.*(ca2-w), -(1.+w)*g
    a10, a11, a12 = ca2/(1.+w)*g, 3.*ca2-1., -g
    a21, a22 = viscosity*g, -3.*(2./3.-ca2-pseudo/pressure/3.+g/tau)
    core = (a00, a01, a10, a11, a12, a21, a22, -(1.+w)/2., viscosity/2.)
    # C = M W - dW/dln(a) for the map W from frozen bins to physical moments.
    eps5 = jnp.sqrt(m.q_5p**2 + x*x)
    weights5 = m.w_5p * (1. + jnp.exp(-m.q_5p))
    d_rho = pref*jnp.sum(weights5/m.q_5p**2 * (x*x/eps5 - 4.*eps5))
    d_pressure = pref/3.*jnp.sum(weights5 * (-4./eps5 - x*x/eps5**3))
    rp_dot = (d_rho+d_pressure)/(rho+pressure)
    delta = densities/rho
    theta = momenta/(rho+pressure)
    sigma = shear/(rho+pressure)
    c_rows = jnp.stack((
        (a00 + 4. - x*x/(eps*eps) + d_rho/rho)*delta, a01*theta,
        a10*delta, (a11 + 4. + rp_dot)*theta, a12*sigma,
        a21*theta, (a22 + 4. + x*x/(eps*eps) + rp_dot)*sigma,
    ))
    result = jnp.concatenate((jnp.stack(scalar + core), c_rows.ravel()))
    assert result.shape == (COUNT,)
    return jnp.pad(result, (0, PAD-COUNT))


def table(pe, grid, bg, params):
    return jax.vmap(lambda t: background_fields(pe, t, bg, params))(grid.knots())


def prepare_inputs(pe, grid, bg, params):
    """Keep ABCMB's starting time, radiation streaming cut and initial state."""
    k = pe.k_axis_perturbations
    args = bg, params
    start = jnp.minimum(jax.vmap(lambda q: pe.get_starting_time(q, args))(k), -10.)
    cut = jax.vmap(lambda q: pe.get_rsa_switch(q, args))(k)
    state = jax.vmap(lambda q, t: pe.initial_conditions_one_k(q, t, args))(k, start)
    saves = pe.lna_grid(bg, params)
    return table(pe, grid, bg, params), start, cut, state, saves
