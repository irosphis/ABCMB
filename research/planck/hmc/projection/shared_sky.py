"""A packed radial projection that shares the same Bessel reads between cosmologies and JVPs.

The moving quadrature is resampled to a frozen fiducial. This changes the
discrete projection. It is opt-in, with a checked distance range. No
Boltzmann history, score or cosmology-dependent source is cached.
"""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import bessel
from abcmb.utils.batching import jvp_stage, pad_directions

from . import channels, lens_map, long_waves
from .operator_table import weights
from .radial import node_spectra


@dataclass(frozen=True)
class Schedule:
    tile: int = 192
    margin: float = 0.06
    order: int = 6
    radials: int = 3
    bounded: bool = False
    limber_moments: bool = False
    angular_response: bool = False
    wave_precision: str = "float64"
    reduce_waves: bool = False

    def __post_init__(self):
        if type(self.limber_moments) is not bool or type(self.angular_response) is not bool:
            raise ValueError("Invalid lensing derivative setting")
        if self.wave_precision not in ("float64", "float32"):
            raise ValueError("Choose float32 or float64 for the coarse wave product")
        if self.wave_precision == "float32" and self.radials != 2:
            raise ValueError("Single wave products use two shared radial families")
        if type(self.reduce_waves) is not bool or (self.reduce_waves and not self.bounded):
            raise ValueError("In-tile integration requires the bounded projection")
        if type(self.bounded) is not bool:
            raise ValueError("Invalid memory schedule")
        if self.radials not in (2, 3):
            raise ValueError("Use either two or three radial families")
        if self.tile < 1 or not 0 < self.margin < 0.25 or self.order not in (5, 6, 7):
            raise ValueError("Invalid tile, scale margin or stencil order")


class Reference(NamedTuple):
    chi: jax.Array
    measure: jax.Array
    tables: tuple


def layout(ss, chi, settings):
    """Omit only structurally zero columns and radial rows in each rectangular tile."""
    k = np.asarray(ss.k_axis_transfer)
    matrix = np.asarray(ss.k_node_matrix)
    indices = ss.lensing_ells_indices
    x_min = np.min(
        np.stack([np.asarray(getattr(bessel, f"xphi{i}_tab")[0, indices]) for i in range(3)]),
        axis=0,
    )
    times = np.asarray(chi)
    if (
        not np.all(np.diff(times) < 0)
        or times[-1] <= 0
        or not np.isfinite(times).all()
        or k[0] <= 0
        or not np.all(np.diff(k) > 0)
        or len(k) % settings.tile
    ):
        raise ValueError("Expected decreasing positive distances and a whole number of wave tiles")
    blocks = []
    order = settings.order
    for start in range(0, len(k), settings.tile):
        stop = start + settings.tile
        lo = np.searchsorted(k, k[start] / (1 + settings.margin), side="right")
        hi = np.searchsorted(k, k[stop - 1] / (1 - settings.margin), side="right")
        # Include a one-node roundoff guard on both sides of the moving stencil.
        left = max(0, min(len(k) - order, lo - order // 2) - 1)
        right = min(len(k), max(0, hi - order // 2) + order + 1)
        active = np.flatnonzero(np.any(matrix[left:right] != 0, axis=0))
        x_max = k[stop - 1] * times[0]
        last = np.flatnonzero(x_min <= np.nextafter(x_max, np.inf))
        if not len(last) or not len(active):
            raise ValueError("Tile has no active field or multipole")
        blocks.append((start, stop, int(active[0]), int(active[-1]) + 1, int(last[-1]) + 1))
    return tuple(blocks)


@partial(jax.jit, static_argnames=("dtype", "chunk", "radials"))
def build_tile(indices, k, chi, *, dtype, chunk=8, radials=3):
    """Form (wave, multipole, radial functions, time) in bounded setup scratch."""

    def part(w):
        x = w[:, None] * chi[None, :]

        def radial(i):
            return jnp.stack(bessel.phi_all(i)[1](x)[:radials], axis=1)

        return jax.vmap(radial)(indices).transpose(1, 0, 2, 3).astype(dtype)

    return jax.lax.map(part, k.reshape(-1, chunk)).reshape(len(k), len(indices), radials, len(chi))


def build(
    ss, chi, measure, settings=Schedule(), *, dtype=jnp.float32, store_single=False, transform=None
):
    """Freeze before the first proposal, from one explicitly recorded reference input."""
    if not ss.use_bessel_tables or ss.ksets is None or not jax.config.x64_enabled:
        raise ValueError("Expected the sparse tabulated ABCMB x64 path")
    if (
        chi.shape != measure.shape
        or chi.ndim != 1
        or chi.dtype != jnp.float64
        or not np.isfinite(measure).all()
    ):
        raise ValueError("Invalid fixed grid")
    if dtype not in (jnp.float32, jnp.float64):
        raise ValueError("Use single or double radial storage")
    if type(store_single) is not bool or (store_single and dtype != jnp.float64):
        raise ValueError("Post-casting requires double-precision tile generation")
    chunks = layout(ss, chi, settings)

    def tile(lo, hi, nl):
        # Preserve the FP64 kernel and the independent conversion used by
        # the two-table comparison. Finish the cast before requesting the
        # next wave tile so its predecessor's FP64 buffer can be reused.
        master = jax.block_until_ready(
            build_tile(
                ss.lensing_ells_indices[:nl],
                ss.k_axis_transfer[lo:hi],
                chi,
                dtype=dtype,
                radials=settings.radials,
                chunk=int(np.gcd(8, hi - lo)),
            )
        )
        if store_single:
            table = jax.block_until_ready(master.astype(jnp.float32))
            return table if transform is None else transform(lo, table)
        if transform is not None:
            raise ValueError("Tile transformations require post-cast single-precision tables")
        return master

    tables = tuple(tile(lo, hi, nl) for lo, hi, _, _, nl in chunks)
    return chunks, jax.tree.map(jax.lax.stop_gradient, Reference(chi, measure, tables))


def shift_time(fields, chi, ref, measure, settings):
    """Apply the physical time stencil once, while there are only coarse fields."""
    scale = chi[0] / ref[0]
    valid = jnp.all(chi[1:] < chi[:-1]) & (chi[-1] > 0) & (jnp.abs(scale - 1) <= settings.margin)
    scale = jnp.where(valid, scale, jnp.nan)
    idx, w = weights(-chi, -scale * ref, settings.order)
    shifted = sum(fields[:, idx[:, i], :] * w[None, :, i, None] for i in range(settings.order))
    return shifted * (scale * measure[None, :, None]), scale


def query_maps(k, partial_matrix, ref_k, scales, order, *, distinct=False):
    """Combine the moving wave stencil, k powers and fixed KSet matrix before any time sum."""

    def sample(s):
        idx, w = weights(k, ref_k / s, order)
        native = k[idx]
        f = jnp.stack((w, w / native**2, w * native), axis=-1)
        m = jnp.einsum("frc,frk->cfk", f, partial_matrix[idx], precision="highest")
        return m if distinct else jnp.stack((m[0], m[1], m[2], m[0]))

    return jax.vmap(sample)(scales)


def refine(k, matrix, ref_k, inputs, scales, dscales, order, *, product_dtype=None):
    """Keep the moving stencil and its derivative in the geometry precision.

    Product precision applies only after forming W(s) and its derivative.
    Pack the value and every direction into one matrix RHS and reuse
    the full-precision derivative map for a single extra product per row.
    """

    def maps(s):
        return query_maps(k, matrix, ref_k, s, order)

    if dscales is None:
        op = maps(scales)
    else:
        op, dop = jax.jvp(maps, (scales,), (jnp.ones_like(scales),))
    if product_dtype is not None:
        op = op.astype(product_dtype)
        inputs = inputs.astype(product_dtype)
        if dscales is not None:
            dop = dop.astype(product_dtype)
            dscales = dscales.astype(product_dtype)
    cols, b, c, t, n = inputs.shape
    all_fields = inputs.transpose(1, 2, 0, 3, 4).reshape(b, c, cols * t, n)
    solved = jnp.matmul(op, all_fields.swapaxes(-2, -1), precision="highest")
    solved = solved.reshape(b, c, len(ref_k), cols, t).transpose(3, 0, 1, 2, 4)
    if dscales is not None:
        shift = jnp.matmul(dop, inputs[0].swapaxes(-2, -1), precision="highest")
        updated = solved[1:] + dscales[:, :, None, None, None] * shift[None]
        solved = jnp.concatenate((solved[:1], updated), axis=0)
    return solved


def transfers(radial, fields, scale_pol, normal, k, chi):
    """Two radial contractions for the entire block of values and physical directions."""
    cols, b, _, nk, nt = fields.shape
    nl = radial.shape[1]
    a, v, c, p = fields.transpose(2, 3, 0, 1, 4).reshape(4, nk, cols * b, nt)
    tr = three_channels(radial, a + v, c, p, scale_pol, normal, k, chi, fields.dtype)
    return tr.transpose(3, 0, 2, 1).reshape(cols, b, 2, nl, nk)


def three_channels(radial, mono, c, p, scale_pol, normal, k, chi, out_dtype):
    """Consume three source matrices directly in wave, row, time order."""
    nk, nl, _, nt = radial.shape
    source = jnp.concatenate((mono, c, p * scale_pol), axis=-1).astype(radial.dtype)
    temp = jnp.einsum("flj,fcj->flc", radial.reshape(nk, nl, 3 * nt), source, precision="highest")
    spin = (jnp.sqrt(6.0) * p / (k[:, None] * chi[None, :])[:, None, :] ** 2).astype(radial.dtype)
    e = jnp.einsum("flt,fct->flc", radial[:, :, 0], spin, precision="highest")
    e = e.astype(out_dtype) * normal[None, :nl, None]
    return jnp.stack((temp.astype(out_dtype), e), axis=0)


def apply(ss, cache, blocks, settings, inputs, scales, dscales, *, quadrature=None, product=None):
    """Run all cosmologies together, wave tiles separately and time in the reduction dimension."""
    ell = bessel.table_ells(ss.lensing_ells_indices).astype(jnp.float64)
    norm = jnp.sqrt(3.0 / 8.0 * (ell + 2.0) * (ell + 1.0) * ell * (ell - 1.0))
    k = ss.k_axis_transfer

    def one(i, data):
        inputs, scales, dscales = data
        lo, hi, left, right, nl = blocks[i]
        table = cache.tables[i]
        if table.shape != (hi - lo, nl, settings.radials, len(cache.chi)):
            raise ValueError("Grid does not match the projection layout")
        if product is not None:
            if settings.radials != 3 or dscales is not None or len(inputs) != 1:
                raise ValueError("Direct three-channel products require a single primal history")
            value = product(
                table,
                k,
                ss.k_node_matrix[:, left:right],
                k[lo:hi],
                inputs[0, ..., left:right],
                scales,
                settings.order,
                ss.scale_pol,
                norm,
                cache.chi,
            )
            return jnp.pad(value, ((0, 0), (0, 0), (0, 0), (0, len(ell) - nl), (0, 0)))
        dense = refine(
            k,
            ss.k_node_matrix[:, left:right],
            k[lo:hi],
            inputs[..., left:right],
            scales,
            dscales,
            settings.order,
            product_dtype=jnp.float32 if settings.wave_precision == "float32" else None,
        )
        if settings.radials == 2:
            from . import two_radials

            value = two_radials.transfers(
                table,
                dense,
                ss.scale_pol,
                norm,
                ell,
                k[lo:hi],
                cache.chi,
                out_dtype=inputs.dtype if settings.wave_precision == "float32" else None,
            )
        else:
            value = transfers(table, dense, ss.scale_pol, norm, k[lo:hi], cache.chi)
        return jnp.pad(value, ((0, 0), (0, 0), (0, 0), (0, len(ell) - nl), (0, 0)))

    if len(blocks) != len(cache.tables) or not blocks:
        raise ValueError("Require one table per wave tile")
    data = inputs, scales, dscales
    if quadrature is not None and not settings.bounded:
        raise ValueError("Supply a bounded schedule with quadrature")
    if not settings.bounded:
        return jnp.concatenate([one(i, data) for i in range(len(blocks))], axis=-1)

    # All tiles produce the same (column, row, T/E, ell, wave) shape.
    # Their sparse input panels and radial tables can differ in shape.
    # Keep each actual panel in its own branch without padding its arithmetic.
    branches = tuple(partial(one, i) for i in range(len(blocks)))

    def tile(i):
        return jax.lax.switch(i, branches, data)

    if quadrature is not None:
        from . import wave_sum

        return wave_sum.reduce_tiles(tile, quadrature, len(blocks))

    # In reverse, replay one tile instead of retaining every dense field.
    parts = jax.lax.map(jax.checkpoint(tile, prevent_cse=False), jnp.arange(len(blocks)))
    return parts.transpose(1, 2, 3, 4, 0, 5).reshape(*parts.shape[1:-1], -1)


def projector(ss, blocks, settings=Schedule(), *, native=None, sweep=None):
    """Share radial blocks and optionally lower the joint Limber stage to a device call."""
    if sweep is not None and not (settings.limber_moments and settings.bounded):
        raise ValueError("The time sweep requires a bounded Limber moment schedule")
    active = np.array([True] * 4 + [False] * 2)

    def sources(pt, bg, p, chi, measure):
        fields, radius, _ = channels.coarse(ss, pt, bg, p)
        return shift_time(fields, radius, chi, measure, settings)

    @eqx.filter_jit
    def project(cache, z, dz, dp, pt, dpt, angular, small_data=()):
        def shift(t, b, p):
            return jax.vmap(sources, in_axes=(0, 0, 0, None, None))(
                t, b, p, cache.chi, cache.measure
            )

        (field, s), dots = jvp_stage(shift, (pt, *z), None if dz is None else (dpt, *dz))
        if dz is None:
            packed, ds = field[None], None
        else:
            packed = jnp.concatenate((field[None], dots[0]))
            ds = dots[1]
        exact = None if native is None else native(small_data, z, dz, pt, dpt)
        quadrature = None
        if settings.reduce_waves:
            from . import wave_sum

            size = 0 if exact is None else exact.shape[-1]
            quadrature = wave_sum.weights(ss, s, ds, z[1], dp, size)
        tr = apply(ss, cache, blocks, settings, packed, s, ds, quadrature=quadrature)
        if settings.reduce_waves and exact is not None:
            weights_native = wave_sum.weights(ss, s, ds, z[1], dp, size, tail=True)
            tr = wave_sum.add_native(tr, exact, weights_native)
        if exact is None:
            exact = jnp.empty((*tr.shape[:3], 0, 0), dtype=tr.dtype)

        use_moments = settings.limber_moments and dz is not None
        if use_moments and sweep is not None:
            from . import limber_sweep

            matter, dmatter = limber_sweep.evaluate(
                ss, angular[1], pt, z, sweep, tangents=(dpt, dz[0], dp)
            )
        elif use_moments:
            from . import primordial

            matter, dmatter = primordial.columns(
                ss, angular[1], pt, z, dpt, dz, dp, bounded=settings.bounded
            )
        else:
            matter = pt, z[0]
            dmatter = None if dz is None else pad_directions((dpt, dz[0]), active)

        def lens(raw, matter, p):
            if use_moments:
                spectra = lens_map.with_potential(
                    ss, angular, raw, matter, response=settings.angular_response
                )
            else:
                t, bg = matter
                spectra = lens_map.from_nodes(
                    ss,
                    angular,
                    raw,
                    t,
                    bg,
                    p,
                    bounded=settings.bounded,
                    response=settings.angular_response,
                )
            tt, te, ee, _, bb = spectra
            return jnp.pad(jnp.stack((tt, ee, bb, te)), ((0, 0), (2, 0))) * (2.7255e6) ** 2

        if settings.reduce_waves:
            tangent = None if dz is None else (tr[1:], dmatter, dp)
            return jvp_stage(jax.vmap(lens), (tr[0], matter, z[1]), tangent)

        def sky(transfer, partial, scale, matter, p):
            if native is not None:
                raw = long_waves.nodes(ss, transfer, partial, scale, p)
            else:
                # The trapezoid on k/scale has the same dk/k weights.
                raw = node_spectra(
                    ss, transfer, dict(n_s=p["n_s"], A_s=p["A_s"] * scale ** (1 - p["n_s"]))
                )
            return lens(raw, matter, p)

        tangent = (
            None
            if dz is None
            else (
                pad_directions(tr[1:], active),
                pad_directions(exact[1:], active),
                pad_directions(ds, active),
                dmatter,
                dp,
            )
        )
        return jvp_stage(jax.vmap(sky), (tr[0], exact[0], s, matter, z[1]), tangent)

    return project
