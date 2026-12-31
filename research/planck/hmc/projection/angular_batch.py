"""A vmap rule for one CUDA angular launch with a shared Wigner table."""

from pathlib import Path

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

from . import angular_ffi

HERE = Path(__file__).resolve().parent


def source(columns, *, attenuation="exp"):
    """The recurrences require an unbroken, ascending ell=2,... table."""
    methods = ("exp", "ratio", "offset", "residual")
    if attenuation == "residual" and columns != 1:
        raise ValueError("Use the residual value kernel and its separate JAX derivative")
    if attenuation not in methods:
        raise ValueError("Unknown attenuation method")
    flag = f"#define ATTENUATION {methods.index(attenuation)}\n"
    return flag + angular_ffi.source(columns) + "\n" + (HERE / "angular_batch.cu").read_text()


def translation_unit(columns, fold, *, attenuation="exp"):
    from research.planck.hmc.operator.device.binding import cuda_unit

    if type(fold) is not int or fold not in (1, 2):
        raise ValueError("Use neighboring blocks or a pair of cosmologies in one block")
    handler = (HERE / "angular_batch.cc").read_text()
    handler = handler.replace("@SPAN@", str(angular_ffi.SPAN)).replace("@FOLD@", str(fold))
    return cuda_unit(
        "angular_batch",
        source(columns, attenuation=attenuation),
        handler.replace("@COLUMNS@", str(columns)),
    )


def across_skies(batch):
    """Move only the two cosmology-dependent inputs into the launch grid."""

    @custom_vmap
    def one(table, mult, powers, angles):
        return batch(table, mult, powers[None], angles[None])[0]

    @one.def_vmap
    def grouped(size, mapped, table, mult, powers, angles):
        if mapped[0] or mapped[1]:
            raise ValueError("The angular batch requires common geometry")
        if not mapped[2]:
            powers = jnp.broadcast_to(powers, (size, *powers.shape))
        if not mapped[3]:
            angles = jnp.broadcast_to(angles, (size, *angles.shape))
        return batch(table, mult, powers, angles), True

    return one


def layout(table, mult, powers, angles, columns, fold):
    nt, fields, nl, width = table.shape
    n = powers.shape[0]
    rows, factors = (1, 14) if columns == 1 else (columns + 2, 42)
    if (
        not 0 < width * fold <= 256
        or fields != 12
        or not 0 < nl <= 65536
        or not 0 < nt <= 65535
        or not 0 < n <= 65535
        or mult.shape != (nl, 12)
        or powers.shape != (n, 3 * columns, nl)
        or angles.shape != (n, nt, factors, width)
        or any(x.dtype != jnp.float64 or x.size >= 2**31 for x in (table, mult, powers, angles))
    ):
        raise ValueError("Expected FP64 angular geometry and batched spectra")
    shape = (n, nt, (nl + angular_ffi.SPAN - 1) // angular_ffi.SPAN, 4 * rows, width)
    dst = jax.ShapeDtypeStruct(shape, jnp.float64)
    if dst.size >= 2**31:
        raise ValueError("Angular workspace exceeds the CUDA offset range")
    return dst


def launcher(columns, *, fold=1, attenuation="exp"):
    from research.planck.hmc.operator.device.binding import register

    target = register(translation_unit(columns, fold, attenuation=attenuation))

    def batch(table, mult, powers, angles):
        dest = layout(table, mult, powers, angles, columns, fold)
        # This FFI receives a native leading batch. A further outer vmap
        # can iterate over distinct batches without replicating geometry.
        return jax.ffi.ffi_call(target, dest, vmap_method="sequential")(table, mult, powers, angles)

    return across_skies(batch)
