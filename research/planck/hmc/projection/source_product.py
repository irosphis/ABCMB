"""Project the two monopole contributions with one coarse-to-transfer product."""

from functools import partial

import jax.numpy as jnp

from . import shared_sky


def channels(k, matrix, waves, fields, scales, order, *, join, single):
    """Map (A,V,C,P) on source modes to (A+V,C,P) on transfer modes.

    V carries the inverse square of the physical transfer wavenumber
    inside its operator, C the first power. Apply both operators before
    combining the monopole. The scale and interpolation stencil are FP64.
    """
    b, nf, nt, n = fields.shape
    if (
        nf != 4
        or matrix.shape != (len(k), n)
        or scales.shape != (b,)
        or any(v.dtype != jnp.float64 for v in (fields, k, matrix, waves, scales))
    ):
        raise ValueError("Require four FP64 source fields and one distance scale per sky")
    ops = shared_sky.query_maps(k, matrix, waves, scales, order, distinct=join)
    rhs = fields.swapaxes(-2, -1)
    if single:
        ops = ops.astype(jnp.float32)
        rhs = rhs.astype(jnp.float32)
    if join:
        # Join the summation axes to eliminate one dense field, without
        # assuming that A and V have the same transfer-mode weights.
        left = ops[:, :2].swapaxes(1, 2).reshape(b, len(waves), 2 * n)
        mono = jnp.matmul(left, rhs[:, :2].reshape(b, 2 * n, nt), precision="highest")
        other = jnp.matmul(ops[:, (2, 0)], rhs[:, 2:], precision="highest")
        return mono, other[:, 0], other[:, 1]
    all_four = jnp.matmul(ops, rhs, precision="highest")
    return all_four[:, 0] + all_four[:, 1], all_four[:, 2], all_four[:, 3]


def transfer(table, k, matrix, waves, fields, scales, order, scale_pol, norm, chi, *, join, single):
    if table.shape != (len(waves), table.shape[1], 3, len(chi)) or fields.shape[2] != len(chi):
        raise ValueError("Require the three original radial families at the same times")
    if single and table.dtype != jnp.float32:
        raise ValueError("Narrow products use single-precision radial tables")
    source = channels(k, matrix, waves, fields, scales, order, join=join, single=single)
    source = tuple(v.swapaxes(0, 1) for v in source)
    factor = jnp.asarray(scale_pol, source[0].dtype) if single else scale_pol
    raw = shared_sky.three_channels(table, *source, factor, norm, waves, chi, jnp.float64)
    return raw.transpose(3, 0, 2, 1)[None]


# The unmodified SSS batch operator already supplies the separate FP64 control.
PRODUCTS = {
    "batch": None,
    "joined64": partial(transfer, join=True, single=False),
    "separate32": partial(transfer, join=False, single=True),
    "joined32": partial(transfer, join=True, single=True),
}
