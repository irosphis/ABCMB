"""ABCMB Friedmann coefficients for an independent modax conformal-time block."""

import jax
import jax.numpy as jnp
import numpy as np


def encode(pe, z, dz):
    """Read coefficients from a previously assembled ABCMB background."""
    return from_parameters(pe, z[1], None if dz is None else dz[1])


def from_parameters(pe, params, directions):
    """Keep the species, neutrino quadrature and initial radiation clock from ABCMB."""
    from abcmb.utils import constants as c
    from abcmb.utils.batching import jvp_stage
    from research.planck.hmc.operator.device.coefficients import species
    from research.planck.hmc.operator.device.source import validate

    validate(pe)
    b, cold, photon, rad, nu = species(pe)
    de = pe.species_list[pe.species_dict["DarkEnergy"]]
    np.testing.assert_array_equal(nu.q_5p, [0.583165, 2.0, 4.0, 7.26582, 13.0])
    np.testing.assert_array_equal(nu.w_5p, [0.0081201, 0.689407, 2.8063, 2.05156, 0.12681])

    def one(p):
        factor = 8.0 * jnp.pi * c.G / (3.0 * c.c_Mpc_over_s**2)
        temp = p["T_nu_massive"] * p["TCMB0"]
        density = p["N_nu_massive"] * 4.0 * temp**4 / (jnp.pi**2 * c.hbar**3 * c.c**3)
        return jnp.stack(
            (
                factor * (photon.rho(0.0, p) + rad.rho(0.0, p)),
                factor * (b.rho(0.0, p) + cold.rho(0.0, p)),
                factor * de.rho(0.0, p),
                factor * density,
                p["m_nu_massive"] / temp,
                jnp.exp(-16.1) * c.c_Mpc_over_s / (c.H0_over_h * jnp.sqrt(p["omega_r"])),
            )
        )

    values, tangent = jvp_stage(
        jax.vmap(one), (params,), None if directions is None else (directions,)
    )
    return values[None] if directions is None else jnp.concatenate((values[None], tangent))
