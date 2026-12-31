"""One full-angle forward correlation kernel with an analytic JAX derivative."""

from pathlib import Path

import jax
import jax.numpy as jnp

from .angular import _correlations, _response
from .angular_blocks import correlations, factors

HERE = Path(__file__).resolve().parent
SPAN = 24


def source(columns=1):
    if type(columns) is not int or not 1 <= columns <= 7:
        raise ValueError("Require the primal and at most six directional powers")
    return (
        f"#define SPAN {SPAN}\n#define COLUMNS {columns}\n" + (HERE / "angular_sum.cu").read_text()
    )


def translation_unit(columns=1):
    from research.planck.hmc.operator.device.binding import cuda_unit

    handler = (HERE / "angular_sum.cc").read_text().replace("@SPAN@", str(SPAN))
    return cuda_unit("angular_sum", source(columns), handler.replace("@COLUMNS@", str(columns)))


def differentiated(launch, *, residual=False):
    """The geometric tables are constants. Differentiate the same sums in JAX.

    Each directional input contracts its powers with the four angular
    kernels and receives the two local derivatives for variance and shear.
    """

    @jax.custom_jvp
    def evaluate(table, mult, powers, sigma, shear):
        data = launch(table, mult, powers, factors(sigma, shear))
        return tuple(jnp.sum(data, axis=1).swapaxes(0, 1))

    @evaluate.defjvp
    def rule(primals, tangents):
        table, mult, powers, sigma, shear = primals

        def reference(p, s, g):
            def one(tile):
                d, x, y = tile
                if residual:
                    from functools import partial

                    return _response(
                        partial(_correlations, correction=True),
                        tuple(p[:, :, None]),
                        x,
                        y,
                        (d, 2 * mult[:, :1]),
                    )
                return _response(correlations, tuple(p[:, :, None]), x, y, (d, mult))

            return jax.lax.map(one, (table, s, g))

        dot = jax.jvp(reference, (powers, sigma, shear), tangents[2:])[1]
        return evaluate(*primals), dot

    evaluate.residual = residual
    return evaluate


def launcher(columns):
    from research.planck.hmc.operator.device.binding import register

    target = register(translation_unit(columns))
    rows, factors = (1, 14) if columns == 1 else (columns + 2, 42)

    def launch(table, mult, powers, angles):
        nt, fields, nl, width = table.shape
        if (
            not 0 < width <= 256
            or fields != 12
            or nl < 1
            or nt < 1
            or mult.shape != (nl, 12)
            or powers.shape != (3 * columns, nl)
            or angles.shape != (nt, factors, width)
            or any(x.dtype != jnp.float64 for x in (table, mult, powers, angles))
        ):
            raise ValueError("Expected FP64 angular geometry and powers")
        shape = (nt, (nl + SPAN - 1) // SPAN, 4 * rows, width)
        dst = jax.ShapeDtypeStruct(shape, jnp.float64)
        return jax.ffi.ffi_call(target, dst, vmap_method="sequential")(table, mult, powers, angles)

    return launch


def make_call():
    return differentiated(launcher(1))
