"""Emit only the four optical channels and the linear lensing density per wave."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.batching import jvp_stage


class SkyTable(NamedTuple):
    """All quantities used by channels.coarse and LinearLens. No other PE outputs."""

    k: jax.Array
    lna: jax.Array
    delta_m: jax.Array
    optical_sources: jax.Array


def join(fields, density):
    """Pack as (k,time,5), retaining the final matter knot for Limber."""
    if fields.shape != (4, len(density) - 1, density.shape[1]):
        raise ValueError("Expected four optical channels and all matter times")
    # The optical integral omits the observer. Its k*chi would be zero.
    return jnp.concatenate((jnp.pad(fields, ((0, 0), (0, 1), (0, 0))), density[None])).T


def unpack(record, lna, k):
    if record.shape != (len(k), len(lna), 5):
        raise ValueError("Sky table and physical grids do not match")
    return SkyTable(k, lna, record[:, :, 4].T, record[:, :-1, :4].T)


def decoder(k):
    def decode(record, times, z, dz):
        if record.shape[0] != times.shape[0] or (dz is None) != (len(record) == 1):
            raise ValueError("Missing physical columns or moving time derivatives")

        def read(raw, t):
            return jax.vmap(unpack, in_axes=(0, 0, None))(raw, t, k)

        dots = None if dz is None else (record[1:], times[1:])
        return jvp_stage(read, (record[0], times[0]), dots)

    return decode


def emitter(pe, ss):
    """Use ABCMB itself to apply all species, RSA substitutions and metric terms."""
    from projection import channels

    columns, reader = pe._table_layout()
    if columns is None or ss.nonlinear:
        raise ValueError("Require compact scalar histories with linear lensing")

    def emit(history, times, k, z, dz):
        if history.shape[-1] != len(columns) or history.shape[2] != len(k):
            raise ValueError("Mismatched PE history or wave tile")

        def one(state, lna, bg, p):
            pt = reader.make_output_table(lna, state.T, (bg, p), k=k)
            fields, _, _ = channels.coarse(ss, pt, bg, p, all_modes=True)
            return join(fields, pt.delta_m)

        # The history already includes f*dt for the moving save positions.
        # Do not stop the derivative of times, background or direct parameters.
        tangent = None if dz is None else (history[1:], times[1:], *dz)
        value, dots = jvp_stage(jax.vmap(one), (history[0], times[0], *z), tangent)
        return value[None] if dots is None else jnp.concatenate((value[None], dots))

    return emit


def build(pe, ss, batch, opts):
    """Integrate a tile, apply the physical source map, then scatter five outputs."""
    from . import tiles
    from .evolution import _reader
    from .hierarchy import KEEP
    from .reader import scales

    waves = np.asarray(pe.k_axis_perturbations)
    if tuple(pe._table_layout()[0] or ()) != KEEP or np.any(np.diff(waves) <= 0):
        raise ValueError("Expected the scalar ABCMB wave and moment layout")
    emit = emitter(pe, ss)
    if opts.wave_tiles == 1:
        reader = _reader(waves, batch, opts)

        def integrate(table, start, cut, initial, saves, z, dz):
            h, status, work = reader(table, start, cut, initial, saves)
            return emit(h, saves, jnp.asarray(waves), z, dz), status, work
    else:
        grid = tiles.schedule(waves, opts.wave_tiles, scales)
        reader = _reader(waves[grid[0][0]], batch, opts)
        integrate = tiles.tiled(reader, waves, batch, 5, opts.aligned, grid, emit=emit)

    return integrate, decoder(jnp.asarray(waves))
