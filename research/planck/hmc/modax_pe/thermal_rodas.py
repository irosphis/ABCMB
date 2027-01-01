"""Optional FP64 Rodas5P for the scalar and two-state HyRex phases only.

This is a small JAX CPU implementation using the coefficients from modax.
It does not invoke the modax GPU perturbation solver for atomic kinetics.
"""

from functools import partial
from typing import ClassVar

import diffrax as dfx
from hyrex import helium, hydrogen
import jax
import jax.numpy as jnp
from modax import _rodas5P as R
import numpy as np

from .saha import AtomicHydrogen, Helium
from .thermal_dense import bind, solve
from .thermal_lu import factors, ThermalLU, LocalChemistry


def arrays():
    """Use the W-transformed modax 0.9.0 tableau (Steinebach, BIT 63:27, 2023).

    Stages 7 and 8 reuse the row for stage 6 and add completed
    increments with unit weight. Columns 16 and 17 are c and d.
    """
    a = np.zeros((8, 8))
    c = np.zeros_like(a)
    t = np.zeros(8)
    d = np.zeros(8)
    for i in range(8):
        for j in range(i):
            a[i, j] = getattr(R, f"A{min(6, i + 1)}{j + 1}") if j < 5 else 1.0
            c[i, j] = getattr(R, f"C{i + 1}{j + 1}")
        if i:
            t[i] = getattr(R, f"C{i + 1}") if i < 5 else 1.0
        if i < 5:
            d[i] = getattr(R, f"D{i + 1}")
    return np.column_stack((a, c, t, d))


COEFFICIENTS = arrays()


class Continuous(dfx.AbstractLocalInterpolation):
    t0: jax.Array
    t1: jax.Array
    y0: jax.Array
    y1: jax.Array
    dense: jax.Array

    def evaluate(self, t0, t1=None, left=True):
        if t1 is not None:
            return self.evaluate(t1) - self.evaluate(t0)
        w, d, h = self.dense
        t = (t0 - self.t0) / (self.t1 - self.t0)
        return (1.0 - t) * self.y0 + t * (self.y1 + (1.0 - t) * (w + t * (d + t * h)))


class ThermalRodas(dfx.AbstractAdaptiveSolver):
    """One Jacobian and one factorization per adaptive trial, including retries.

    Each of the eight increments solves
    (I/gamma - h J) k_i = h f(t+c_i h, y+A_i k) + h^2 d_i f_t + C_i k.
    HyRex is nonautonomous. Use both derivatives at the start of the
    trial. Save the eighth increment for Diffrax's embedded error test.
    """

    term_structure: ClassVar = dfx.ODETerm
    interpolation_cls: ClassVar = Continuous

    def order(self, terms):
        return 5

    def init(self, terms, t0, t1, y0, args):
        return None

    def func(self, terms, t0, y0, args):
        return terms.vf(t0, y0, args)

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        if y0.shape not in ((), (1,), (2,)) or y0.dtype != jnp.float64:
            raise ValueError("Require scalar or two-coordinate FP64 chemistry")
        h = t1 - t0

        def f(t, y):
            v = terms.vf(t, y, args)
            return v, v

        (ft, J), f0 = jax.jacfwd(f, argnums=(0, 1), has_aux=True)(t0, y0)
        n = y0.size
        fac = factors(jnp.eye(n) / R.GAMMA - h * J.reshape(n, n))

        def solve(v):
            return ThermalLU().compute(fac, v, {})[0]

        k0 = solve(h * (f0 + h * R.D1 * ft))
        init = jnp.zeros((8, *y0.shape), y0.dtype).at[0].set(k0)

        def stage(i, k):
            row = jnp.asarray(COEFFICIENTS)[i]
            z = y0 + row[:8] @ k
            fv = terms.vf(t0 + h * row[16], z, args)
            residual = h * (fv + h * row[17] * ft) + row[8:16] @ k
            return k.at[i].set(solve(residual))

        k = jax.lax.fori_loop(1, 8, stage, init)
        y1 = y0 + jnp.asarray(COEFFICIENTS[-1, :8]) @ k + k[-1]
        dense = jnp.asarray(R.DENSE_ROWS) @ k
        # Signal a failed factorization to the adaptive controller. Never
        # accept a finite output with an unusable dense interpolant.
        good = jnp.all(jnp.isfinite(y1)) & jnp.all(jnp.isfinite(dense))
        error = jnp.where(good, k[-1], jnp.inf)
        return y1, error, dict(y0=y0, y1=y1, dense=dense), None, dfx.RESULTS.successful


_rodas = partial(solve, replacement=ThermalRodas())


class _He(Helium):
    solve_HeII_full = bind(helium.helium_model.solve_HeII_full, _rodas)


class _H(AtomicHydrogen):
    solve_emla_twophoton = bind(hydrogen.hydrogen_model.solve_emla_twophoton, _rodas)
    solve_emla = bind(hydrogen.hydrogen_model.solve_emla, _rodas)
    solve_TLA = bind(hydrogen.hydrogen_model.solve_TLA, _rodas)


class RodasChemistry(LocalChemistry):
    def species(self):
        if not self.panels:
            raise ValueError("Require the panel prefix")
        return _He, _H


class HydrogenRodas(LocalChemistry):
    """Retain the Kvaerno3 helium threshold and accelerate only hydrogen."""

    def species(self):
        from .thermal_dense import _He as NativeHelium

        if not self.panels:
            raise ValueError("Require the panel prefix")
        return NativeHelium, _H
