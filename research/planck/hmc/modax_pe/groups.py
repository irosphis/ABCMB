"""Apply modax's max_directions_per_thread strategy to precomputed upstreams."""

import jax.numpy as jnp
import numpy as np


def sizes(directions, limit):
    """Choose the same group count and balanced width as modax._blocks._along."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Use a positive integer for the directions per thread")
    copies = 1 if not limit or not directions else -(-directions // limit)
    return copies, -(-directions // copies)


def grouped(solver, tab, initial, t, p, weights, *, constants, limit, **kwargs):
    """Assign adjacent threads to copies of a trajectory, including its table.

    The perturbed source is a previously computed HyRex history. Re-evaluating
    that history through the public graph per direction would repeat the CPU
    work. The reader can instead split columns of its input arrays. Each copy
    uses the identical primal for step control. The counters returned here
    describe one physical evolution. Multiply by copies for actual work.
    """
    cols, batch, modes, _ = initial.shape
    copies, width = sizes(cols - 1, limit)
    if copies == 1:
        return solver(tab, initial, t, p, weights, constants=constants, **kwargs)

    indices = np.arange(1, copies * width + 1).reshape(copies, width)
    # Fill an incomplete group with a duplicate of the last direction.
    # This column is discarded as soon as the segment returns.
    indices = np.pad(np.minimum(indices, cols - 1), ((0, 0), (1, 0)))

    def split(a):
        # (columns, batch, ...) to (width + 1, batch * copies, ...)
        subset = a[indices].swapaxes(0, 1).swapaxes(1, 2)
        return subset.reshape(width + 1, batch * copies, *a.shape[2:])

    def restore(a):
        # (width + 1, batch * copies, ...) to (columns, batch, ...)
        shaped = a.reshape(width + 1, batch, copies, *a.shape[2:])
        value = shaped[0, :, 0]
        tangent = jnp.moveaxis(shaped[1:], 2, 0).reshape(copies * width, batch, *a.shape[2:])
        return jnp.concatenate((value[None], tangent[: cols - 1]), 0), shaped[0]

    table = jnp.moveaxis(split(jnp.moveaxis(tab, 2, 0)), 0, 2)
    end, saved, steps = solver(
        table,
        split(initial),
        jnp.repeat(t, copies, axis=0),
        jnp.repeat(p, copies, axis=0),
        np.repeat(weights, copies, axis=0),
        constants=split(constants) if constants is not None else None,
        **kwargs,
    )
    end, primals = restore(end)
    saved, histories = restore(saved)
    steps = steps.reshape(batch, copies, modes, steps.shape[-1])
    # Any divergence between copies invalidates that mode. A different
    # primal would make the reassembled Jacobian inconsistent.
    ok = jnp.all(steps == steps[:, :1], axis=(1, 3))
    ok &= jnp.all(primals == primals[:, :1], axis=(1, 3))
    ok &= jnp.all(histories == histories[:, :1], axis=(1, 3, 4))
    return jnp.where(ok[None, ..., None], end, jnp.nan), saved, steps[:, 0]
