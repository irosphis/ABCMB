"""Apply modax's max_directions_per_thread strategy to precomputed upstreams."""

import jax.numpy as jnp
import numpy as np


def sizes(directions, limit):
    """Choose the same group count and balanced width as modax._blocks._along."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Use a positive integer for the directions per thread")
    copies = 1 if not limit or not directions else -(-directions // limit)
    return copies, -(-directions // copies)


def grouped(
    solver,
    tab,
    initial,
    t,
    p,
    weights,
    *,
    constants,
    limit,
    passive_tau=False,
    shared_steps=False,
    **kwargs,
):
    """Assign adjacent threads to copies of a trajectory, including its table.

    The perturbed source is a previously computed HyRex history. Re-evaluating
    that history through the public graph per direction would repeat the CPU
    work. The reader can instead split columns of its input arrays. Each copy
    normally uses the identical primal for step control. In that case
    multiply the counters by copies for actual work. The optional
    anchored prefix instead returns counts for two cohorts.
    """
    cols, batch, modes, _ = initial.shape
    copies, width = sizes(cols - 1, limit)
    anchor = kwargs.get("window_control", False)
    if anchor and (cols != 5 or copies != 4 or width != 1):
        raise ValueError("An anchored solve needs four independent directions")
    if shared_steps and not anchor:
        raise ValueError("Shared primal steps require the four live response copies")
    if passive_tau and (not anchor or constants is None or kwargs.get("audit_skips")):
        raise ValueError("Passive tau requires a compact anchor and independent copy counters")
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
    times = jnp.repeat(t, copies, axis=0)
    if anchor:
        # Repeat the start for the first copy, the next requested time
        # for each follower. In both cases remove this extra knot on exit.
        leader = (jnp.arange(batch * copies) % copies == 0)[:, None, None]
        if shared_steps:
            # All live copies use the same trial ceiling. Only the two
            # pre-fluid intervals have a window before the first save.
            if kwargs.get("phase") == "early":
                marker = times[..., 1:2]
                kwargs["shared_steps"] = True
            else:
                marker = times[..., :1]
        else:
            marker = jnp.where(leader, times[..., :1], times[..., 1:2])
        times = jnp.concatenate((times[..., :1], marker, times[..., 1:]), axis=-1)
    if passive_tau:
        from . import passive

        idle = passive.eligible(tab, initial, constants, t)
        times = passive.shorten(times, idle)
        kwargs["separate_tau"] = True
    end, saved, steps = solver(
        table,
        split(initial),
        times,
        jnp.repeat(p, copies, axis=0),
        np.repeat(weights, copies, axis=0),
        constants=split(constants) if constants is not None else None,
        **kwargs,
    )
    if anchor:
        saved = jnp.concatenate((saved[..., :1, :], saved[..., 2:, :]), axis=-2)
    end, primals = restore(end)
    saved, histories = restore(saved)
    steps = steps.reshape(batch, copies, modes, steps.shape[-1])
    if anchor:
        # Compare within the identical controller cohort. Re-anchor
        # tangent trajectories on the accurate primal at every event.
        if passive_tau:
            ok = passive.check(primals, histories, steps, end[4], saved[4], idle)
        else:
            ok = jnp.all(steps[:, 1:] == steps[:, 1:2], axis=(1, 3))
            ok &= jnp.all(primals[:, 1:] == primals[:, 1:2], axis=(1, 3))
            ok &= jnp.all(histories[:, 1:] == histories[:, 1:2], axis=(1, 3, 4))
        if shared_steps:
            # The passive check already compares both live followers and
            # every active tau copy to copy one. Include the anchor as well.
            ok &= jnp.all(steps[:, 0] == steps[:, 1], axis=-1)
            ok &= jnp.all(primals[:, 0] == primals[:, 1], axis=-1)
            ok &= jnp.all(histories[:, 0] == histories[:, 1], axis=(-1, -2))
        ok &= jnp.all(jnp.isfinite(primals), axis=(1, 3))
        ok &= jnp.all(jnp.isfinite(histories), axis=(1, 3, 4))
        counts = jnp.concatenate((steps[:, 0], steps[:, 1]), axis=-1)
        if passive_tau:
            avoided = jnp.where(idle, steps[:, 1, :, 2], 0)
            counts = jnp.concatenate((counts, avoided[..., None]), axis=-1)
        return jnp.where(ok[None, ..., None], end, jnp.nan), saved, counts
    # Any divergence between copies invalidates that mode. A different
    # primal would make the reassembled Jacobian inconsistent.
    ok = jnp.all(steps == steps[:, :1], axis=(1, 3))
    ok &= jnp.all(primals == primals[:, :1], axis=(1, 3))
    ok &= jnp.all(histories == histories[:, :1], axis=(1, 3, 4))
    return jnp.where(ok[None, ..., None], end, jnp.nan), saved, steps[:, 0]
