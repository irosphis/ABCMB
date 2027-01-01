"""One reversible Gaussian rotation, driven by a new physical Jacobian at the endpoint."""

import jax.numpy as jnp
import numpy as np

from .active_frame import N_ACTIVE
from .pilot_kicks import finish, propose


def geometry(root, shift, mean):
    """Express a common pilot center in each chain's original affine coordinates."""
    shift, root, mean = map(np.asarray, (shift, root, mean))
    if (
        shift.ndim != 2
        or mean.shape != shift.shape[1:]
        or root.shape != (shift.shape[1],) * 2
        or shift.shape[1] <= N_ACTIVE
        or np.any(root[:N_ACTIVE, N_ACTIVE:] != 0)
    ):
        raise ValueError("Need a common triangular physical transformation")
    origin = np.linalg.solve(root, (mean - shift).T).T
    np.testing.assert_allclose(
        shift + origin @ root.T, np.broadcast_to(mean, shift.shape), rtol=0, atol=1e-11
    )
    return origin


def orbit(evaluate, origin):
    """Keep only the last sky columns, even when updating the foreground nuisance block.

    The kick and rotation algebra is shared with the frozen-response
    kernel. The sky, score, force and column cache here all come from
    one call to the joint ABCMB and Planck evaluation.
    """
    origin = jnp.asarray(origin)

    def travel(start, dt, steps, root, *context):
        if (
            steps != 1
            or start.position.shape != origin.shape
            or start.position.shape[-1] <= N_ACTIVE
        ):
            raise ValueError("Expected one live rotation per trajectory")
        if len(context) == 1:
            optical, frame = context[0], None
        elif len(context) == 3 and context[1] is None:
            optical, _, frame = context
        else:
            raise ValueError("Expected optical geometry and an optional frozen frame")
        position, velocity = propose(start, origin, dt, frame)
        _, force, parts, ld, rows, sky, columns = evaluate(position, root, optical)
        if columns.shape != (6, *sky.shape):
            raise ValueError("Missing physical endpoint derivatives")
        state, trace = finish(
            position, velocity, origin, dt, (parts, ld, rows, force, sky), frame
        )
        return state, trace, columns

    return travel
