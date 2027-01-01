"""Evaluate the physical Limber integral and its first-order columns inside time blocks."""

from pathlib import Path

import jax
import jax.numpy as jnp
from abcmb.utils.batching import jvp_stage

from . import factored_limber, lens_map, primordial, spline_blocks

SPAN = 16
HERE = Path(__file__).resolve().parent


def source(rows):
    if type(rows) is not int or rows not in (1, 2, 5):
        raise ValueError("Use the value and zero, one or four physical directions")
    return f"#define ROWS {rows}\n#define SPAN {SPAN}\n" + (HERE / "limber_sweep.cu").read_text()


def translation_unit(rows):
    from research.planck.hmc.operator.device.binding import cuda_unit

    header = (HERE / "limber_sweep.cc").read_text()
    header = header.replace("@SPAN@", str(SPAN)).replace("@ROWS@", str(rows))
    return cuda_unit("limber_sweep", source(rows), header)


def output_shape(rows, x, ell, nodes, fields, spline, high):
    batch, columns, nt, n = fields.shape
    if (
        not 0 < batch <= 65535
        or not 2 <= nt <= 65535
        or rows != columns
        or n != 3
        or x.ndim != 1
        or len(x) < 4
        or len(ell) == 0
        or ell.shape != (len(ell), 2)
        or high.ndim != 4
        or high.shape[:3] != (batch, rows, nt)
        or high.shape[-1] < 2
        or nodes.shape != (batch, high.shape[-1] + 1, 2)
        or spline.shape != (batch, rows, nt, len(x), 2)
        or any(v.dtype != jnp.float64 for v in (x, ell, nodes, fields, spline, high))
    ):
        raise ValueError("Unexpected FP64 Limber input layout")
    return jax.ShapeDtypeStruct((batch, (nt + SPAN - 1) // SPAN, rows + 1, len(ell)), jnp.float64)


def make_call(rows):
    from research.planck.hmc.operator.device.binding import register

    target = register(translation_unit(rows))

    def launch(*args):
        out = output_shape(rows, *args)
        return jax.ffi.ffi_call(target, out, vmap_method="sequential")(*args)

    return launch


def _inputs(lens, ells, pt, bg, params):
    """Prepare the same weights and moving densities as the two-moment JAX control."""
    (chi, weight, density), norm = factored_limber.history(lens, ells, pt, bg, params)
    values, slopes = lens.maps.refine(density[:, : lens.n] / pt.k[None, : lens.n] ** 2)
    fields = jnp.stack((chi, jnp.log(chi), weight), axis=-1)
    spline = jnp.stack((values, slopes), axis=-1)
    high = jnp.log(jnp.abs(density[:, lens.n - 1 :]))
    return fields, spline, high, norm


def evaluate(ss, maps, pt, z, launch, *, tangents=None, multipoles=None):
    """Return the potential and the explicit six-column or tau-only response.

    By construction wave numbers are fixed. Detect a parameter-dependent
    wave grid at the boundary rather than silently dropping its tangent.
    """
    if not isinstance(maps, spline_blocks.Blocks):
        raise TypeError("Use the compact spline operator")
    bg, p = z
    lens = lens_map.LinearLens(ss, maps)
    ells = ss.lensing_ells if multipoles is None else multipoles
    lam = ells + 0.5
    ell = jnp.stack((lam, jnp.log(lam)), axis=-1)
    valid = jnp.all(jnp.diff(pt.k, axis=1) > 0, axis=1) & (pt.k[:, 0] > 0)
    keep = jnp.concatenate((pt.k[:, :1], pt.k[:, lens.n - 1 :]), axis=1)
    knots = jnp.stack((keep, jnp.log(keep)), axis=-1)
    seed = None
    if tangents is not None:
        dpt, dbg, dp = tangents
        if dpt.k.shape[0] not in (1, 4):
            raise ValueError("Expected one or four dynamical directions")
        valid &= jnp.all(dpt.k == 0, axis=(0, 2))
        seed = dpt, dbg, jax.tree.map(lambda a: a[:-2], dp)

    def inputs(t, b, p):
        return _inputs(lens, ells, t, b, p)

    y, dy = jvp_stage(jax.vmap(inputs), (pt, bg, p), seed)
    if dy is None:
        columns = jax.tree.map(lambda a: a[:, None], y)
    else:
        columns = jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)).swapaxes(0, 1), y, dy)

    fields, spline, high, norm = columns
    valid &= jnp.all((fields[:, 0, :, 0] > 0) & jnp.isfinite(fields[:, 0, :, 0]), axis=1)
    raw = launch(lens.x, ell, knots, fields, spline, high).sum(axis=1)
    pp = norm[:, 0] * raw[:, 0]
    pp = jnp.where(valid[:, None], pp, jnp.nan)
    if tangents is None:
        return pp, None
    # Differentiate the normalization once per multipole after reducing
    # all times. The final two seeds are analytic primordial responses.
    active = norm[:, :1] * raw[:, 1:-1] + norm[:, 1:] * raw[:, :1]
    tilt = jnp.log(lam / lens.k_pivot) * pp - norm[:, 0] * raw[:, -1]
    return pp, primordial.restore(pp, tilt, active.swapaxes(0, 1), p, dp)
