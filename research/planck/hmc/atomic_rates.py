"""Specialize HyRex hydrogen rates for the pinned uniform tables on the CPU."""

from inspect import signature

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hyrex import constants as c, recomb_functions as tab
from hyrex.helium import helium_model
from hyrex.hydrogen import hydrogen_model
from hyrex.hyrex import recomb_model


def table_data():
    a = np.asarray(tab.alpha_tab).reshape(tab.NTR, tab.NTM, 4)[:, :, :2]
    r = np.asarray(tab.R_tab)
    if a.shape != (100, 40, 2) or r.shape != (100,) or np.any(a <= 0) or np.any(r <= 0):
        raise ValueError("Expected the positive HyRex effective-rate tables")
    temp, ratio = np.asarray(tab.TR_axis), np.asarray(tab.T_RATIO_axis)
    for grid in (temp, ratio):
        np.testing.assert_allclose(grid, np.linspace(grid[0], grid[-1], len(grid)),
                                   atol=2.e-15, rtol=0.)
    return np.log(a), np.log(r), temp, ratio


ALPHA, TRANSITION, TEMPERATURE, RATIO = table_data()


def cell(value, left, right, size):
    """Closed interval with constant extrapolation and a valid right neighbor."""
    z = (value-left)*((size-1)/(right-left))
    z = jnp.where(z < 0., 0., jnp.where(z > size-1, float(size-1), z))
    i = jnp.minimum(z.astype(jnp.int32), size-2)
    return i, z-i


def rates(tr, tm):
    """Bilinear log rates, detailed balance at tm=tr and the 2p to 2s rate."""
    i, u = cell(jnp.log(tr), TEMPERATURE[0], TEMPERATURE[-1], len(TEMPERATURE))
    j, v = cell(tm/tr, RATIO[0], RATIO[-1], len(RATIO))
    a, r = jnp.asarray(ALPHA), jnp.asarray(TRANSITION)
    lower = (1.-u)*a[i, j]+u*a[i+1, j]
    upper = (1.-u)*a[i, j+1]+u*a[i+1, j+1]
    alpha = jnp.exp((1.-v)*lower+v*upper)
    thermal = jnp.exp((1.-u)*a[i, -1]+u*a[i+1, -1])
    phase = (2.*jnp.pi*c.mu_e*tr/(2.*jnp.pi*c.hbar)**2)**1.5/c.c**3
    balance = jnp.exp(-.25*c.rydberg/tr)*phase
    transition = jnp.exp((1.-u)*r[i]+u*r[i+1])
    return alpha[0], alpha[1], balance*thermal[0], balance*thermal[1]/3., transition


class Hydrogen(hydrogen_model):
    """Retain the parent phases, event handling, step control and saved grids."""

    def get_current_correction_func(self, TCMB, args):
        _, p = args
        t = self.swift
        i, u = cell(TCMB, c.kB*t[0, 0], c.kB*t[-1, 0], len(t))
        values = t[i, 1:]+u*(t[i+1, 1:]-t[i, 1:])
        h = p["omega_b"]*(1.-p["YHe"])
        return (values[0]+(p["omega_cb"]-.14175)*values[1]+(h-.01689)*values[2]
                +(p["Neff"]-3.046)*values[3])

    def dxe_dlna_twophoton(self, xe, TCMB, Tm, H, nH, Delta):
        a, b, beta, gamma, r = rates(TCMB, Tm)
        s = c.R2s1s
        p = self.Lyn_esc_rate(2, H, nH, 1.-xe)/(1.+Delta)
        # Subtract the thermal populations (q,3q) before solving.
        q = (1.-xe)*jnp.exp(-c.E21/TCMB)
        x = xe**2*nH
        f, g = x*a-beta*q, x*b-3.*gamma*q
        u, v = s+beta, p+gamma
        determinant = u*v+r*(u+3.*v)
        return -((s*(v+r)+3.*p*r)*f+(s*r+p*(u+3.*r))*g)/(determinant*H)


class Recombination(recomb_model):
    """Use the same helium module, then specialize the two affected hydrogen rates."""

    def __init__(self, original):
        # Copy the *actual* mesh, including any CPU/GPU construction roundoff.
        self.integration_spacing = original.integration_spacing
        self.z1 = original.z1
        self.twog_redshift = original.twog_redshift
        self.He4equil_redshift = original.He4equil_redshift
        self.lna_axis_full = jax.device_put(original.lna_axis_full, jax.devices("cpu")[0])
        self.idx_4He_equil = jax.device_put(original.idx_4He_equil, jax.devices("cpu")[0])
        self.adjoint = original.adjoint

    def get_history(self, args, *unused, **kwargs):
        early = self.lna_axis_full[self.idx_4He_equil]
        xe, t = helium_model(early, adjoint=self.adjoint)(args)
        return Hydrogen(xe, t, -jnp.log(1+self.z1), t.lastval, self.twog_redshift,
                        adjoint=self.adjoint)(args)


def specialize(model):
    """Replace the default instance only. Never change the installed HyRex modules."""
    old = model.RecModel
    if type(old) is not recomb_model:
        raise TypeError("Expected the default HyRex model")
    with jax.default_device(jax.devices("cpu")[0]):
        new = Recombination(old)
        t = np.asarray(signature(Hydrogen.__init__).parameters["swift"].default)
        if t.shape != (265, 5) or not np.all(np.diff(t[:, 0]) == 10.):
            raise ValueError("Expected the standard uniform Swift table")
        for k in ("lna_axis_full", "idx_4He_equil", "integration_spacing",
                  "z1", "twog_redshift", "He4equil_redshift"):
            np.testing.assert_array_equal(getattr(new, k), getattr(old, k))
        return eqx.tree_at(lambda x: x.RecModel, model, new)
