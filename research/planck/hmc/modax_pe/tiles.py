"""Bound the modax scratch space without splitting cosmologies or time histories."""

import jax
import jax.numpy as jnp
import numpy as np


def schedule(waves, tiles, scales):
    """Arrange the same fixed list of error weights in every tile.

    modax 0.9.0 converts the component weights to NumPy during tracing.
    Split each constant tolerance tier independently. Padding repeats the
    final wave of that tier and has a destination beyond the output grid.
    """
    if not 1 <= tiles <= len(waves):
        raise ValueError("Need at least one physical mode per tile")
    # The weights and the state rescaling can both vary with wavenumber.
    scale, weight = scales(waves, 1)
    tiers = np.column_stack((scale, weight))
    boundaries = np.flatnonzero(np.any(np.diff(tiers, axis=0) != 0.0, axis=1)) + 1
    inputs, outputs = [], []
    for group in np.split(np.arange(len(waves), dtype=np.int32), boundaries):
        width = (len(group) + tiles - 1) // tiles
        index = np.arange(width * tiles).reshape(width, tiles).T
        src = group[np.minimum(index, len(group) - 1)]
        inputs.append(src)
        outputs.append(np.where(index < len(group), src, len(waves)))
    ids = np.concatenate(inputs, axis=1)
    dst = np.concatenate(outputs, axis=1)
    # Give discarded lanes distinct keys so the scatter can promise uniqueness.
    pad = dst == len(waves)
    dst[pad] += np.arange(pad.sum(), dtype=dst.dtype)
    if (
        not np.all(tiers[ids] == tiers[ids[:1]])
        or not np.all(np.diff(ids, axis=-1) > 0)
        or not np.array_equal(np.sort(dst.ravel()), np.arange(dst.size))
    ):
        raise ValueError("Inconsistent physical layout or error weights")
    return ids, dst


def tiled(reader, waves, batch, fields, aligned, grid, *, emit=None):
    """Integrate every mode at every save time, one wave tile at a time."""
    n = len(waves)

    def evaluate(table, start, cut, initial, saves, *context):
        if context and emit is None:
            raise ValueError("Tile context needs an output transform")
        if (
            initial.shape[1:3] != (batch, n)
            or start.shape != initial.shape[:-1]
            or cut.shape != start.shape
        ):
            raise ValueError("Mismatched wave axis")
        size = (initial.shape[0], batch, n, saves.shape[-1], fields)
        out = (
            jnp.zeros(size, jnp.result_type(initial, jnp.asarray(waves))),
            jnp.ones((batch, n, 4), jnp.int32),
            jnp.zeros((batch, n, 4 if aligned else 1, 3), jnp.int32),
        )

        def advance(carry, indices):
            src, dst = indices
            history, status, work = reader(
                table,
                start[:, :, src],
                cut[:, :, src],
                initial[:, :, src],
                saves,
                tile_k=jnp.asarray(waves)[src],
            )
            if emit is not None:
                # Reduce while this tile is live. The carry never holds the full
                # coefficient history for all wave numbers.
                history = emit(history, saves, jnp.asarray(waves)[src], *context)
            # Output is in native ABCMB order. Only the extra padding is discarded.
            h, s, w = carry
            h = h.at[:, :, dst].set(history, mode="drop", unique_indices=True)
            s = s.at[:, dst].set(status, mode="drop", unique_indices=True)
            w = w.at[:, dst].set(work, mode="drop", unique_indices=True)
            return (h, s, w), None

        return jax.lax.scan(advance, out, grid)[0]

    return evaluate
