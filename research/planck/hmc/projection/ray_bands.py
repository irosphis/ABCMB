"""Keep only the (wave, time, multipole) support needed by a compact sky.

The band and late-time cut follow the resolution policy in DISCO-CMB
1.1.0. The sources, angular kernels, rescaling, time samples and KSets
are ABCMB's. All masks are functions of a fixed fiducial grid.
"""

from functools import partial
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils import bessel
from . import shared_sky, source_product, time_panels, wave_sum

K_LATE = 0.02
Z_LATE = 40.0
TAIL = 2500.0
EARLY = 80
PANELS = 5
N_TIME = EARLY + 8 * PANELS


def epochs(lna, distance):
    t = np.asarray(lna, np.float64)
    if t.shape != (500,) or not np.all(np.diff(t) > 0) or t[-1] != 0 or not float(distance) > 0:
        raise ValueError("Expected the ABCMB time saves and distance to last scattering")
    return dict(
        last_scattering=float(distance),
        late_index=int(np.searchsorted(t, -np.log1p(Z_LATE), side="right")),
    )


def plan(stop):
    if not EARLY + 8 * PANELS <= stop <= 499:
        raise ValueError("Invalid late-time cutoff")
    parts = np.array_split(np.arange(EARLY, stop), PANELS)
    nt = len(parts[0])
    ids = np.zeros((PANELS, nt), dtype=np.int32)
    q = np.zeros((*ids.shape, 8), np.float64)
    for i, index in enumerate(parts):
        ids[i, : len(index)] = index
        q[i, : len(index)] = time_panels.gram(len(index))
    return time_panels.Panels(np.arange(EARLY, dtype=np.int32), ids, q)


def support(k, ell, dmax, star):
    """Mask of allowed pairs, including the low-ell evanescent region."""
    k, ell = np.asarray(k), np.asarray(ell)
    if not 0 < star <= dmax or not np.all(k > 0) or not np.all(ell >= 2):
        raise ValueError("Invalid fiducial radial geometry")
    return (k[:, None] * dmax >= ell - 4 * np.cbrt(ell)) & (k[:, None] * star <= ell + TAIL)


def taper(k, stop):
    z = np.clip(np.log(np.asarray(k) / K_LATE) / np.log(2.0), 0.0, 1.0)
    return np.where(np.arange(499)[None, :] < stop, 1.0, 0.5 * (1.0 + np.cos(np.pi * z[:, None])))


def bounds(mask, blocks):
    result = []
    for lo, hi, _, _, nl in blocks:
        indices = np.flatnonzero(mask[lo:hi, :nl].any(0))
        result.append((int(indices[0]), int(indices[-1]) + 1) if len(indices) else (0, 0))
    return tuple(result)


def metadata(blocks, ranges, clock, *, cmb=184):
    time_panels.validate(blocks, cmb=cmb)
    count = 0
    for (lo, hi, _, _, nl), (i, j) in zip(blocks, ranges, strict=True):
        if not (0 <= i <= j <= nl) or (lo < time_panels.START_WAVE and i != 0):
            raise ValueError("Invalid wave-band layout")
        count += (hi - lo) * (j - i) * (3 * 499 if lo < time_panels.START_WAVE else 4 * N_TIME)
    rule = time_panels.metadata(blocks, cmb=cmb)
    p = plan(clock["late_index"])
    digest = hashlib.sha256(b"".join(a.tobytes() for a in p))
    rule.update(
        table_bytes=count * 4,
        build_storage="band and compress per tile",
        time_projection=dict(
            rule="band120",
            first_wave=time_panels.START_WAVE,
            columns=N_TIME,
            full=499,
            basis_sha256=digest.hexdigest(),
            z_late=Z_LATE,
            k_late=K_LATE,
            tail=TAIL,
            clock=clock,
            ranges=[list(p) for p in ranges],
        ),
    )
    return rule


def operator(ss, blocks, ranges, settings, panels, *, unroll, recompute=False):
    """Contract the surviving rectangles, then integrate each wave exactly once."""
    cmb = ss.k_node_matrix.shape[1]
    time_panels.validate(blocks, cmb=cmb)
    k = ss.k_axis_transfer
    ell = bessel.table_ells(ss.lensing_ells_indices).astype(jnp.float64)
    norm = jnp.sqrt(3.0 / 8.0 * (ell + 2) * (ell + 1) * ell * (ell - 1))

    def apply(cache, fields, scales, weights, dscales=None):
        packed = dscales is not None
        shape = (len(scales), 4, 499, cmb)
        if packed and dscales.shape != (4, len(scales)):
            raise ValueError("Expected four independent scale derivatives")
        if (
            fields.shape != ((5, *shape) if packed else shape)
            or weights.shape != (7 if packed else 1, len(scales), len(k))
        ):
            raise ValueError("Mismatched wave, time, or batch axis")
        start = cmb - (184 - time_panels.KEEP_MODES)
        small = time_panels.project(fields[..., start:].swapaxes(-1, -2), panels).swapaxes(-1, -2)
        shape = (len(weights), len(scales), 3, len(ell))

        def one(i, _):
            lo, hi, left, right, _ = blocks[i]
            a, b = ranges[i]
            if a == b:
                return jnp.zeros(shape, jnp.float64)
            args = (cache.tables[i], k, ss.k_node_matrix[:, left:right], k[lo:hi])
            if packed:
                from .packed_bands import transfer

                low = lo < time_panels.START_WAVE
                tr = transfer(
                    *args,
                    fields[..., left:right] if low else small[..., left - start : right - start],
                    scales,
                    dscales,
                    settings.order,
                    ss.scale_pol,
                    norm[a:b],
                    cache.chi if low else None,
                )
            elif lo < time_panels.START_WAVE:
                tr = source_product.PRODUCTS["separate32"](
                    *args,
                    fields[..., left:right],
                    scales,
                    settings.order,
                    ss.scale_pol,
                    norm,
                    cache.chi,
                )
            else:
                tr = time_panels.transfer(
                    *args,
                    small[..., left - start : right - start],
                    scales,
                    settings.order,
                    ss.scale_pol,
                    norm[a:b],
                )
            subtotal = wave_sum.integrate(tr, weights[..., lo:hi])
            return jnp.pad(subtotal, ((0, 0), (0, 0), (0, 0), (a, len(ell) - b)))

        active = [i for i, (a, b) in enumerate(ranges) if b > a]
        if unroll:
            return jnp.stack([one(i, None) for i in active]).sum(axis=0)
        branches = tuple(partial(one, i) for i in active)

        def dispatch(i):
            return jax.lax.switch(i, branches, None)

        # Reverse mode can otherwise retain the union of all differently sized
        # branch intermediates at each of the thirteen scan iterations.
        step = jax.checkpoint(dispatch, prevent_cse=False) if recompute else dispatch
        parts = jax.lax.map(step, jnp.arange(len(branches)))
        return jnp.sum(parts, axis=0)

    return apply


def builder(ss, chi, measure, settings, clock, *, unroll=False):
    """Store no late high-k columns or inactive multipole rectangles."""
    blocks = shared_sky.layout(ss, chi, settings)
    k = np.asarray(ss.k_axis_transfer)
    if k[time_panels.START_WAVE] < 2 * K_LATE:
        raise ValueError("High-wave panels would discard nonzero late sources")
    mask = support(
        k,
        np.asarray(bessel.table_ells(ss.lensing_ells_indices)),
        float(chi[0]),
        clock["last_scattering"],
    )
    ranges = bounds(mask, blocks)
    info = metadata(blocks, ranges, clock, cmb=ss.k_node_matrix.shape[1])
    lookup = {lo: (hi, a, b) for (lo, hi, *_), (a, b) in zip(blocks, ranges, strict=True)}
    panels = jax.tree.map(jnp.asarray, plan(clock["late_index"]))

    @jax.jit
    def compress(tile, chi, panels):
        t = time_panels.project(tile.astype(jnp.float64), panels)
        e = time_panels.project(tile[:, :, 0].astype(jnp.float64) / chi**2, panels)
        return t.astype(jnp.float32), e.astype(jnp.float32)

    def pack(lo, table):
        hi, a, b = lookup[lo]
        if a == b:
            return ()
        tile = table[:, a:b] * jnp.asarray(mask[lo:hi, a:b])[:, :, None, None]
        if lo < time_panels.START_WAVE:
            scale = jnp.asarray(taper(k[lo:hi], clock["late_index"]), jnp.float32)
            return jax.block_until_ready(tile * scale[:, None, None, :])
        return jax.block_until_ready(compress(tile, chi, panels))

    _, cache = shared_sky.build(
        ss, chi, measure, settings, dtype=jnp.float64, store_single=True, transform=pack
    )
    if info["table_bytes"] != sum(x.nbytes for x in jax.tree.leaves(cache.tables)):
        raise ValueError("Optical table byte counts disagree")
    apply = operator(ss, blocks, ranges, settings, panels, unroll=unroll)
    return blocks, cache, info, apply
