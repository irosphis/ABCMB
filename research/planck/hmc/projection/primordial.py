"""Keep primordial power seeds out of the density interpolation in linear lensing."""

import jax
import jax.numpy as jnp
from abcmb.utils.batching import jvp_stage

from . import lens_map


def restore(pp, tilt, early, p, dp):
    """Append the last two seed responses, including the sampled amplitude chain rule."""
    n = len(early)
    if pp.ndim != 2 or tilt.shape != pp.shape or n not in (1, 4) or early.shape != (n, *pp.shape):
        raise ValueError("Expected one or four dynamic directions and potential spectra")
    batch = len(pp)
    if p["A_s"].shape != (batch,) or p["n_s"].shape != (batch,):
        raise ValueError("Use scalar primordial parameters per row")
    if set(dp) != set(p) or any(dp[k].shape != (n + 2, *v.shape) for k, v in p.items()):
        raise ValueError("The last two directions must be amplitude and tilt")

    amplitude = p["A_s"]
    valid = (amplitude > 0) & jnp.isfinite(amplitude)
    for name, seeds in dp.items():
        if name not in ("A_s", "n_s"):
            # Fail the affected chain if a new parameterization couples either
            # of the reserved directions to the transfer or expansion history.
            tail = seeds[-2:].reshape(2, batch, -1)
            valid &= jnp.all(tail == 0, axis=(0, 2))

    relative = dp["A_s"][-2:] / amplitude[None, :]
    final = relative[..., None] * pp + dp["n_s"][-2:, :, None] * tilt
    all_columns = jnp.concatenate((early, final))
    return jnp.where(valid[None, :, None], all_columns, jnp.nan)


def columns(ss, maps, pt, z, dpt, dz, dp, *, bounded):
    """Use ABCMB's original tangent seeds for the moving density histories."""
    bg, p = z
    lens = lens_map.LinearLens(ss, maps)

    def integral(t, b, params):
        return lens_map.potential(
            lens, ss.lensing_ells, t, b, params, bounded=bounded, tilt_moment=True
        )

    # Only the primal first log moment is consumed. No derivative of it
    # is needed in this first-order contraction.
    early = jax.tree.map(lambda a: a[:-2], dp)
    (pp, tilt), (dpp, _) = jvp_stage(jax.vmap(integral), (pt, bg, p), (dpt, dz[0], early))
    return pp, restore(pp, tilt, dpp, p, dp)
