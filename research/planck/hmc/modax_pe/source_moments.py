"""Five scalar CMB observables evaluated on dense saves of the pinned ABCMB model.

The coefficients are evaluated at the physical save times, independently of
the interpolating table used by the differential equations. See channels.coarse.
"""

import jax
import jax.numpy as jnp
from research.planck.hmc.operator.device.coefficients import background_fields

from .hierarchy import KEEP

# The scalar formula below reads this precise compact moment order.
EXPECTED = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    17,
    18,
    19,
    28,
    29,
    30,
    46,
    47,
    48,
    64,
    65,
    66,
    82,
    83,
    84,
    100,
    101,
    102,
)


def constants(pe, ss, times, z):
    """Pack two rows of 17 FP64 values per save. Share them over all wave numbers."""
    cols, _ = pe._table_layout()
    if cols is None or tuple(cols) != EXPECTED or KEEP != EXPECTED or ss.nonlinear:
        raise ValueError("Require the pinned compact scalar reader with linear lensing")
    if any(float(x) != 1.0 for x in (ss.scale_sw, ss.scale_isw, ss.scale_dop)):
        raise ValueError("This scalar emitter requires the physical source scale factors")
    if times.ndim != 3 or times.shape[0] != 1 or times.dtype != jnp.float64:
        raise ValueError("Only value solves with physical FP64 saves are supported")

    def row(t, bg, params):
        v = background_fields(pe, t, bg, params)
        ah = bg.aH(t, params)
        fields = jnp.stack(
            (bg.visibility(t, params), bg.visibility_prime(t, params), bg.expmkappa(t), ah)
        )
        return jnp.concatenate((jnp.stack((t, v[1], ah * bg.aH_prime(t, params))), v[3:30], fields))

    return jax.vmap(jax.vmap(row, in_axes=(0, None, None)))(times[0], *z)


def scalar(k, rsa, y, b):
    """One linear observation of the 25 compact moments, in ABCMB KEEP order."""
    k2 = k * k
    eta, dc, db, tb = y[0], y[1], y[2], y[3]
    h = b[33]
    matter = b[11] * dc + b[10] * db + b[14] * y[13] + b[15] * y[16] + b[16] * y[19] + b[17] * y[22]
    dm = matter / (b[10] + b[11] + b[17])
    h0 = k2 * b[9] * eta + matter
    if rsa:
        # The streaming substitution first obtains h' without radiation.
        # Use this value only for the replacement moments, then include both
        # radiation species in the output metric as the native reader does.
        dr = 4.0 / k2 * (h * h * h0 - k2 * eta)
        dg = dr - 4.0 * (tb + h * h0 / 2.0) / k2 * (b[3] * h)
        tr = b[25] * h0
        tg = (b[25] + b[26] / k2) * h0 + b[27] * tb / k2 + b[28] * db + b[29] * eta
        rad_shear = 0.0
        pol = 0.0
    else:
        dg, tg, dr, tr = y[4], y[5], y[10], y[11]
        rad_shear = b[19] * y[6] + b[20] * y[12]
        pol = 2.0 * y[6] + y[7] + y[9]
    hp = h0 + b[12] * dg + b[13] * dr
    ep = (
        b[18] * tb
        + b[19] * tg
        + b[20] * tr
        + b[21] * y[14]
        + b[22] * y[17]
        + b[23] * y[20]
        + b[24] * y[23]
    ) / k2
    shear = (
        rad_shear
        + b[24] * y[24]
        + 2.0 / 3.0 * h * (b[21] * b[6] * y[15] + b[22] * b[7] * y[18] + b[23] * b[8] * y[21])
    )
    alpha = h * (hp + 6.0 * ep) / 2.0 / k2
    ap = eta * b[1] - 2.0 * alpha - 3.0 * shear / k2
    tp = -tb + b[5] * k2 * db + b[4] * (tg - tb)
    g, gp, e = b[30], b[31], b[32]
    monopole = (
        g * (dg / 4.0 + h * ap)
        + g * (eta - h * ap - 2.0 * h * alpha)
        + 2.0 * e * (h * ep - b[2] * alpha - h * h * ap)
        + h * (g * ap + gp * alpha)
    )
    velocity = h * (g * tp + gp * tb)
    dipole = e * (h * ap + 2.0 * h * alpha - eta)
    return monopole, velocity, dipole, g * pol / 8.0, dm


def dense(history, weights, k, cuts):
    """Independent vectorized observation for CPU replay and derivative checks."""
    if (
        history.shape != (1, len(weights), len(k), weights.shape[1], len(KEEP))
        or weights.shape[2] != 34
    ):
        raise ValueError("Incompatible scalar history and output coefficients")
    if cuts.shape != history.shape[:3]:
        raise ValueError("All physical waves need a radiation switching time")

    def one(wave, cut, state, b):
        def emit(x, t):
            delta = jax.lax.cond(
                t[0] > cut, lambda: scalar(wave, True, x, t), lambda: scalar(wave, False, x, t)
            )
            return jnp.stack(delta)

        return jax.vmap(emit)(state, b)

    read = jax.vmap(one, in_axes=(0, 0, 0, None))
    result = jax.vmap(read, in_axes=(None, 0, 0, 0))(k, cuts[0], history[0], weights)
    return result.at[:, :, -1, :4].set(0)[None]


def build(pe, ss, batch, opts):
    """Value-only stage with the same caller interface as source_tiles.build."""
    from . import evolution, source_tiles
    from .step_limit import describe

    if not describe().get("physical_sources"):
        raise ValueError("Use modax_pe.source_store to prepare an isolated overlay")
    if opts.wave_tiles != 1:
        raise ValueError("In-kernel emission consumes the full wave grid")
    k = pe.k_axis_perturbations
    solve = evolution.solve(k, batch, opts)

    def integrate(table, start, cut, initial, saves, z, dz):
        if dz is not None:
            raise ValueError("Use source_tiles for sensitivity histories")
        obs = constants(pe, ss, saves, z)
        return solve(table, start, cut, initial, saves, source_weights=obs)

    return integrate, source_tiles.decoder(jnp.asarray(k))
