"""Project both sides of the scalar optical integral onto short time panels.

All physical sources are solved at all 500 saves. The panel map applies
only to the 499-point high-wave optical sum on a frozen common grid.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils import bessel

from . import shared_sky, source_product, wave_sum

START_WAVE = 384
KEEP_MODES = 122
CHANNELS = 224


class Panels(NamedTuple):
    keep: np.ndarray
    index: np.ndarray
    q: np.ndarray


def gram(n):
    """Eight discrete orthonormal polynomials on n equally spaced samples.

    Integer numerators remove BLAS-dependent last bits in a QR factorization.
    The norm is formed once per column using exact integer accumulation.
    """
    from math import sqrt

    if n < 8:
        raise ValueError("A time panel must contain at least eight distinct samples")
    x = [2 * i + 1 - n for i in range(n)]
    columns = [[1] * n, x]
    for j in range(1, 7):
        a, b = 2 * j + 1, j**2 * (n**2 - j**2)
        columns.append(
            [a * v * q - b * p for v, q, p in zip(x, columns[-1], columns[-2], strict=True)]
        )
    result = np.empty((n, 8), np.float64)
    for j, col in enumerate(columns):
        norm = sqrt(sum(k * k for k in col))
        result[:, j] = [k / norm for k in col]
    return result


def plan():
    """Retain two resolved windows and eight discrete polynomial moments per panel."""
    keep = np.r_[0:80, 320:384]
    parts = [*np.array_split(np.arange(80, 320), 7), *np.array_split(np.arange(384, 499), 3)]
    longest = max(map(len, parts))
    ids = np.zeros((len(parts), longest), dtype=np.int32)
    q = np.zeros((*ids.shape, 8), np.float64)
    for i, indices in enumerate(parts):
        ids[i, : len(indices)] = indices
        q[i, : len(indices)] = gram(len(indices))
    return Panels(keep.astype(np.int32), ids, q)


def project(x, panels):
    """Apply Q^T along the final axis without a 499 by 224 dense product."""
    if x.shape[-1] != 499 or x.dtype != jnp.float64:
        raise ValueError("Expected the full FP64 scalar time axis without the observer")
    keep, ids, q = panels
    moments = jnp.einsum("...pt,ptd->...pd", x[..., ids], q, precision="highest")
    return jnp.concatenate((x[..., keep], moments.reshape(*x.shape[:-1], -1)), axis=-1)


def validate(blocks, *, cmb=184):
    """Restrict the experiment to the audited ABCMB grid and time convention."""
    if cmb not in (148, 184):
        raise ValueError("Unrecognized CMB mode count")
    start = cmb - (184 - KEEP_MODES)
    if len(blocks) != 13 or any(
        (lo, hi) != (192 * i, 192 * (i + 1))
        or not (0 <= left < right <= cmb)
        or nl < 1
        or nl > 130
        or (lo >= START_WAVE and left < start)
        for i, (lo, hi, left, right, nl) in enumerate(blocks)
    ):
        raise ValueError("Use 13 ABCMB panels and the pinned sparse wave supports")


def radial(table, chi, panels):
    """Project the original three radial columns and a fourth for E.

    The polarization sources have one moment array shared by T and E.
    The observer factor chi^-2 belongs inside the projected E weights.
    """
    if (
        table.ndim != 4
        or table.shape[2:] != (3, 499)
        or table.dtype != jnp.float32
        or chi.shape != (499,)
        or chi.dtype != jnp.float64
    ):
        raise ValueError("Require three shared FP32 tables and fixed FP64 distances")

    def one(group):
        r = group.astype(jnp.float64)
        t = project(r, panels)
        e = project(r[:, :, 0] / chi**2, panels)
        return t.astype(jnp.float32), e.astype(jnp.float32)

    # Bound construction scratch. The old table can be released after each tile.
    width = int(np.gcd(8, len(table)))
    t, e = jax.lax.map(one, table.reshape(-1, width, *table.shape[1:]))
    return t.reshape(*table.shape[:-1], CHANNELS), e.reshape(*table.shape[:2], CHANNELS)


def transfer(pair, k, matrix, waves, fields, scales, order, scale_pol, norm):
    """Temperature and E transfers on one wave tile after the change of time basis."""
    t, e = pair
    n, nl = t.shape[:2]
    channels = fields.shape[2]
    if (
        t.shape != (n, nl, 3, channels)
        or e.shape != (n, nl, channels)
        or channels == 0
        or n != len(waves)
    ):
        raise ValueError("Mismatched projected time axes")
    m, c, p = source_product.channels(
        k, matrix, waves, fields, scales, order, join=False, single=True
    )
    return contract(pair, waves, m, c, p, scale_pol, norm)


def contract(pair, waves, m, c, p, scale_pol, norm):
    """Apply a projected radial pair to sources indexed by row, wave and moment."""
    t, e = pair
    n, nl = t.shape[:2]
    raw = jnp.concatenate((m, c, p * jnp.asarray(scale_pol, p.dtype)), axis=-1).swapaxes(0, 1)
    temp = jnp.einsum("wlt,wbt->wlb", t.reshape(n, nl, -1), raw, precision="highest")
    spin = jnp.einsum("wlt,wbt->wlb", e, p.swapaxes(0, 1), precision="highest")
    spin = (
        spin.astype(jnp.float64) * norm[None, :nl, None] * (jnp.sqrt(6.0) / waves**2)[:, None, None]
    )
    return jnp.stack((temp.astype(jnp.float64), spin)).transpose(3, 0, 2, 1)[None]


def operator(ss, blocks, settings):
    """Prepare the wave reduction. Inputs are the same shifted fields and quadrature."""
    validate(blocks)
    if (
        settings.radials != 3
        or not settings.bounded
        or not settings.reduce_waves
        or settings.order != 6
        or ss.k_node_matrix.shape != (2496, 184)
    ):
        raise ValueError("Require the audited bounded three-family wave reduction")
    k = ss.k_axis_transfer
    ell = bessel.table_ells(ss.lensing_ells_indices).astype(jnp.float64)
    norm = jnp.sqrt(3.0 / 8.0 * (ell + 2) * (ell + 1) * ell * (ell - 1))

    def apply(cache, panels, fields, scales, weights):
        if (
            fields.shape != (len(scales), 4, 499, 184)
            or len(cache.tables) != len(blocks)
            or weights.shape != (1, len(scales), len(k))
        ):
            raise ValueError("Supply one fully sampled physical sky per position")
        # Project only the 62 relevant coarse modes once, outside all wave tiles.
        reduced = project(fields[..., KEEP_MODES:].swapaxes(-1, -2), panels).swapaxes(-1, -2)

        def one(i, _):
            lo, hi, l, r, nl = blocks[i]
            table = cache.tables[i]
            args = (table, k, ss.k_node_matrix[:, l:r], k[lo:hi])
            if lo < START_WAVE:
                value = source_product.PRODUCTS["separate32"](
                    *args, fields[..., l:r], scales, settings.order, ss.scale_pol, norm, cache.chi
                )
            else:
                value = transfer(
                    *args,
                    reduced[..., l - KEEP_MODES : r - KEEP_MODES],
                    scales,
                    settings.order,
                    ss.scale_pol,
                    norm,
                )
            return jnp.pad(value, ((0, 0), (0, 0), (0, 0), (0, len(ell) - nl), (0, 0)))

        branches = tuple(partial(one, i) for i in range(len(blocks)))
        return wave_sum.reduce_tiles(
            lambda i: jax.lax.switch(i, branches, None), weights, len(blocks)
        )

    return apply


def metadata(blocks, *, cmb=184):
    """Sizes of the unprojected scratch and retained inputs for this precise rule."""
    import hashlib

    validate(blocks, cmb=cmb)

    def size(lo):
        return 3 * 499 if lo < START_WAVE else 4 * CHANNELS

    terms = [int(hi - lo) * int(nl) for lo, hi, _, _, nl in blocks]
    original = sum(terms) * 3 * 499
    basis = plan()
    digest = hashlib.sha256()
    for part in basis:
        digest.update(np.ascontiguousarray(part).tobytes())
    return dict(
        storage="float32",
        build_storage="cast and project per tile",
        table_bytes=sum(n * size(row[0]) * 4 for row, n in zip(blocks, terms, strict=True)),
        master_table_bytes=original * 8,
        largest_master_tile_bytes=max(terms) * 3 * 499 * 8,
        time_projection=dict(
            rule="legendre224",
            first_wave=START_WAVE,
            columns=CHANNELS,
            full=499,
            basis_sha256=digest.hexdigest(),
        ),
    )


def recompress(cache, blocks, panels):
    """Compare both operators on one rounded set of tables without regenerating geometry."""
    validate(blocks)
    change = jax.jit(radial)
    return cache._replace(
        tables=tuple(
            jax.block_until_ready(change(tile, cache.chi, panels)) if lo >= START_WAVE else tile
            for tile, (lo, *_) in zip(cache.tables, blocks, strict=True)
        )
    )


def builder(ss, chi, measure, settings):
    """Construct one tile at a time and return a bound value-only contraction."""
    if chi.shape != (499,) or not np.all(np.asarray(chi) > 0):
        raise ValueError("Use the pinned increasing-time, positive-distance grid")
    panels = jax.tree.map(jnp.asarray, plan())
    convert = jax.jit(radial)

    def compress(lo, table):
        if lo < START_WAVE:
            return table
        return jax.block_until_ready(convert(table, chi, panels))

    blocks, cache = shared_sky.build(
        ss, chi, measure, settings, dtype=jnp.float64, store_single=True, transform=compress
    )
    info = metadata(blocks)
    if info["table_bytes"] != sum(x.nbytes for x in jax.tree.leaves(cache.tables)):
        raise ValueError("Projected tables disagree with the recorded layout")
    apply = operator(ss, blocks, settings)

    def high(table, fields, scales, w):
        return apply(table, panels, fields, scales, w)

    return blocks, cache, info, high
