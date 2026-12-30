"""Compute independent conformal-time and opacity increments on ABCMB's own grids.

Neither RHS depends on the corresponding integral. The electron history is
still obtained by solving the original HyRex equations. The full cell clock is
for proposals. The optional thermal_values endpoint retains the original
expansion clock and specializes only the opacity accumulation.
"""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from abcmb.background import Background, BackgroundPreRecomb, ReionizationModelFromTau
from abcmb.utils import constants as c


def increments(fn, x, order):
    """Gauss-Legendre rules on adjacent cells, including the partial first cell."""
    if x.ndim != 1 or x.size < 2 or x.dtype != jnp.float64:
        raise ValueError("Use a double-precision grid with at least one interval")
    if type(order) is not int or order not in (2, 4, 8, 16):
        raise ValueError("Supported cell orders are 2, 4, 8 and 16")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = 0.5 * jnp.diff(x)
    at = x[:-1, None] + half[:, None] * jnp.asarray(1.0 + nodes)
    y = jax.vmap(fn)(at.ravel()).reshape(at.shape)
    return half * jnp.sum(y * jnp.asarray(weights), axis=-1)


def prefix(fn, x, order, *, reverse=False):
    """Accumulate from the physical boundary, avoiding subtraction of large totals."""
    cells = increments(fn, x, order)
    if reverse:
        return jnp.pad(jnp.cumsum(cells[::-1])[::-1], (0, 1))
    return jnp.pad(jnp.cumsum(cells), (1, 0))


class Depth(NamedTuple):
    x: jax.Array
    values: jax.Array
    slopes: jax.Array

    def evaluate(self, t):
        """Hermite dense output on the last cells of the uniform grid plus one short cell.

        ABCMB evaluates only at the knots. Retain the physical slope even
        there so derivatives of the query time are well defined.
        """
        x, y, d = self
        step = (x[-1] - x[1]) / (x.size - 2)
        i = (1 + jnp.floor((t - x[1]) / step).astype(jnp.int32)).clip(0, x.size - 2)
        h = x[i + 1] - x[i]
        u = (t - x[i]) / h
        a = y[i] * ((1.0 + 2.0 * u) * (1.0 - u) ** 2)
        b = y[i + 1] * ((3.0 - 2.0 * u) * u**2)
        v = h * u * (1.0 - u) * ((1.0 - u) * d[i] - u * d[i + 1])
        return jnp.where((t >= x[0]) & (t <= x[-1]), a + b + v, jnp.nan)


def tail(grid, start):
    """ABCMB stores a static grid and clips the beginning of each quadrature."""
    first = int(np.searchsorted(np.asarray(grid), start, side="right"))
    if not 0 < first < grid.size - 1:
        raise ValueError("Integration boundary must lie inside the ABCMB time grid")
    return first, jnp.concatenate((jnp.array([start], grid.dtype), grid[first:]))


class Expansion(BackgroundPreRecomb):
    """Tabulate clock increments independently while preserving the radiation branch."""

    order: int = eqx.field(static=True)

    def __init__(self, model, params, order):
        self.order = order
        super().__init__(params, model.species_list, model.RecModel, adjoint=model.adjoint)

    def _tabulate_conformal_time(self, params):
        start = -16.1
        i, x = tail(self.lna_tau_tab, start)

        def early(t):
            return jnp.exp(t) / (c.H0_over_h / c.c_Mpc_over_s) / jnp.sqrt(params["omega_r"])

        def density(t):
            return 1.0 / self.aH(t, params)

        late = early(start) + prefix(density, x, self.order)[1:]
        return jnp.concatenate((early(self.lna_tau_tab[:i]), late))


class Scattering(Background):
    """Leave ionization physics, visibility evaluation and all events with ABCMB."""

    order: int = eqx.field(static=True)

    def __init__(self, model, params, pre, rec, order):
        self.order = order
        super().__init__(
            pre,
            rec,
            params,
            ReionizationModelFromTau,
            differentiate_transfer_start=model.specs.get("differentiate_transfer_start", False),
        )

    def _tabulate_optical_depth(self, params):
        _, x = tail(self.lna_tau_tab, -10.0)

        def density(t):
            return 1.0 / self.tau_c(t, params) / self.aH(t, params)

        return Depth(x, prefix(density, x, self.order, reverse=True), -jax.vmap(density)(x))


def stages(model, order):
    """Specialize only the two scalar quadratures of the fixed-tau physical model."""
    if not model.specs["input_tau_reion"]:
        raise ValueError("Cell integrals require ABCMB's optical-depth parameterization")
    pre = jax.vmap(lambda p: Expansion(model, p, order))
    post = jax.vmap(lambda p, a, b: Scattering(model, p, a, b, order))
    return pre, post
