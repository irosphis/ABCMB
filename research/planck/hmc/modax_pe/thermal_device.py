"""Run the ABCMB thermal history across independent cosmologies, without a host callback."""

import jax

from .thermal_values import producer


def grouped(native, rows):
    """Map a single batch into the paired layout consumed by the spectral stages."""
    if rows < 2 or rows % 2:
        raise ValueError("Require complete physical pairs")

    @jax.jit
    def evaluate(x):
        if x.shape != (rows, 6):
            raise ValueError("Supply the fixed number of six-parameter cosmologies")
        result = native(x, False)
        return jax.tree.map(lambda a: a.reshape(rows // 2, 2, *a.shape[1:]), result)

    return evaluate


def build(model, rows, *, parallel_saves=False, thermal_rodas=False):
    """Keep the original expansion clock, Saha panels, opacity cells and tiny LU."""
    return grouped(
        producer(
            model,
            "opacity",
            thermal_lu=True,
            parallel=True,
            parallel_saves=parallel_saves,
            thermal_rodas=thermal_rodas,
        ),
        rows,
    )
