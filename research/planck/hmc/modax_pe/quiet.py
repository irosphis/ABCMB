"""Skip rigorously dormant optical-depth sensitivities in a grouped modax solve.

The joint controller tests the primal only. Each sensitivity group has
the same primal and integration times. An omitted lane can borrow those
from a sibling if its tangent initial data, parameters and entire
Hermite input on the interval are exactly zero.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np


def layout(waves, batch, prefix):
    """Rows are wave-major, then cosmology, then the four physical directions."""
    if batch % 4 or batch <= 0 or type(prefix) is not int or not 0 < prefix <= waves:
        raise ValueError("Expected four copies and a valid prefix of the descending mode grid")
    idx = np.arange(waves * batch, dtype=np.int32)
    idle = (idx // batch < prefix) & (idx % 4 == 3)
    keep = idx[~idle]
    # An omitted row follows the copy for h. They share the same primal.
    inverse = np.cumsum(~idle, dtype=np.int32) - 1
    return keep, inverse, idle


def supported(table, y0, parameters, times, prefix):
    """Check exact zero through each endpoint and two extra grid nodes.

    The extra nodes include the right-hand knot and guard endpoint
    roundoff. Test the actual interpolant values and slopes, including the
    centered-difference stencil. A zero at the endpoint alone is insufficient.
    """
    batch, nodes, cols, fields = table.shape
    if cols != 2 or batch % 4 or nodes < 3 or fields % 2 != 1:
        raise ValueError("Expected one tangent with a Hermite table in each solver row")

    def quiet(a):
        if a.shape[0] % batch or a.shape[-1] % 2:
            raise ValueError("Expected one tangent and its primal")
        packed = a.reshape(-1, batch, 2, a.shape[-1] // 2)
        return jnp.all(packed[:prefix, 3::4, 1, :] == 0.0)

    knots = table[3::4, :, 0, 0]
    end = times.reshape(-1, batch, times.shape[-1])[:prefix, 3::4, -1].max(axis=0)
    previous = jnp.pad(knots[:, :-2], ((0, 0), (2, 0)), mode="edge")
    inspect = previous <= end[:, None]
    tangent = table[3::4, :, 1, 1:]
    clean = jnp.all(jnp.where(inspect[..., None], tangent == 0, True))
    valid = jnp.all(jnp.isfinite(end) & (end <= knots[:, -1]))
    return valid & clean & quiet(y0) & quiet(parameters)


def evaluate(launch, y0, t, p, table, rows, settings, prefix):
    """Restore the original public layout and fall back without dropping any physical direction."""
    batch = table.shape[0]
    keep, inverse, idle = layout(len(rows) // batch, batch, prefix)
    ok = supported(table, y0, p, t, prefix)
    short = replace(settings, error_weights=settings.error_weights[keep])

    def run():
        final, saved, stats = launch(y0[keep], t[keep], p[keep], rows[keep], short)

        def restore(a):
            if a.shape[-2] != 2:
                raise ValueError("Expected one primal and one tangent in the solver result")
            mask = idle.reshape(len(rows), *(1,) * (a.ndim - 3), 1)
            primal = a[inverse, ..., 0, :]
            tangent = jnp.where(mask, 0.0, a[inverse, ..., 1, :])
            return jnp.stack((primal, tangent), axis=-2)

        h = restore(final.reshape(len(keep), 1, 2, -1)).reshape(len(rows), 1, -1)
        return h, restore(saved), jax.tree.map(lambda a: a[inverse], stats)

    end, history, stats = jax.lax.cond(ok, run, lambda: launch(y0, t, p, rows, settings))
    return end, history, {**stats, "elided": ok}


def audit(steps, elided, prefix):
    """Record avoided copies per mode on the actual branch, with zero for a fallback."""
    use = jnp.arange(steps.shape[1]) < prefix
    saved = jnp.where(elided & use[None, :], steps[..., 2], 0)
    return jnp.concatenate((steps, saved[..., None]), axis=-1)
