"""Reduce a live Einstein-Boltzmann solution to five moving CMB observables.

The 34 observation coefficients depend on cosmology and observation time.
Each background row is shared over every wave number. The time shift of
the moment itself has already been applied by evolution.solve.
"""

import jax
import jax.numpy as jnp
from abcmb.utils.batching import jvp_stage

from . import source_moments, source_tiles


def contract(history, weights, waves, cuts):
    """Apply C=L(b)y and dC=L(b)dy+[dL(b)]y at fixed RSA branch membership.

    The radiation streaming gate is the same strict comparison as in the
    ABCMB output reader. The boundary term belongs to the ODE response. No
    new derivative of the sampled first-hit operation is introduced here.
    """
    if (
        history.ndim != 5
        or history.shape[:3] != cuts.shape
        or history.shape[0] != 5
        or history.shape[2] != len(waves)
        or history.shape[-1] != 25
        or weights.shape != (*history.shape[:2], history.shape[3], 34)
        or any(a.dtype != jnp.float64 for a in (history, weights, waves, cuts))
    ):
        raise ValueError("Require one FP64 primal and four matching moment and coefficient responses")

    # Mask the five outputs instead of batching a conditional over
    # 25 moments and 34 background inputs. The radiation gate is fixed
    # on each smooth piece of the observation map.
    k = waves[None, :, None]
    rsa = weights[0, :, None, :, 0] > cuts[0, :, :, None]

    def at_fixed_branch(state, coeff):
        y = tuple(jnp.moveaxis(state, -1, 0))
        b = tuple(jnp.moveaxis(coeff[:, None], -1, 0))
        early = source_moments.scalar(k, False, y, b)
        late = source_moments.scalar(k, True, y, b)
        fields = jnp.stack(
            [jnp.where(rsa, right, left) for left, right in zip(early, late, strict=True)], -1
        )
        return fields.at[:, :, -1, :4].set(0)

    primal, dots = jax.vmap(
        lambda y, b: jax.jvp(at_fixed_branch, (history[0], weights[0]), (y, b)),
        out_axes=(None, 0),
    )(history[1:], weights[1:])
    return jnp.concatenate((primal[None], dots))


def build(model):
    """Form the background response once per time, outside the k map."""
    pe, ss = model.PE, model.SS
    waves = jnp.asarray(pe.k_axis_perturbations)

    def observer(times, bg, params):
        return source_moments.constants(pe, ss, times[None], (bg, params))

    def emit(history, times, z, dz, cuts):
        if times.shape != (5, history.shape[1], history.shape[3]) or dz is None:
            raise ValueError("Moving observation times and background derivatives are required")
        b, db = jvp_stage(observer, (times[0], *z), (times[1:], *dz))
        return contract(history, jnp.concatenate((b[None], db)), waves, cuts)

    return emit, source_tiles.decoder(waves)


def projection(model, optical, width):
    """Consume each history before forming spectral derivatives, including the two primordial ones."""
    from . import pipeline

    emit, decode = build(model)
    project = pipeline.projection(decode, optical, width)

    def reduced(history, times, bg, geometry, cuts):
        fields = emit(history, times, bg[0], bg[1], cuts)
        return project(fields, times, bg, geometry)

    return reduced
