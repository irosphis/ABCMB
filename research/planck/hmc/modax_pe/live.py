"""In-process bridge for the direct ABCMB endpoint, including real physical JVPs.

HyRex stays on the CPU. No arrays are serialized between the background,
Enzyme integration, projection and Planck stages in this path.
"""

from dataclasses import asdict, replace
from importlib.metadata import version

import jax
import modax
import numpy as np
from endpoint import Endpoint
from projection.radial import projector
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from .evolution import Options, solve
from .step_limit import describe


def settings(variant, rate=512, *, precision="double"):
    if variant not in ("compact", "full", "loop", "reduced"):
        raise ValueError("Unknown modax configuration")
    if precision not in ("double", "single") or modax.precision != precision:
        raise ValueError("The requested precision must match this process's modax precision")
    if modax.target != "cuda":
        raise ValueError("Use the CUDA target in the direct endpoint")
    loop = variant == "loop"
    return Options(
        rate=rate,
        compact=variant != "full",
        drop_frozen=variant == "reduced",
        stage_loop=loop,
        fused=not loop,
        lu="fp32" if precision == "single" else "fp64",
    )


def configuration(variant, rate, *, precision="double"):
    return {
        "method": "modax.Rodas5P",
        "variant": variant,
        "options": asdict(settings(variant, rate, precision=precision)),
        "versions": {
            name: version(name)
            for name in ("modax-solvers", "numba-enzyme-cuda", "numba-cuda-mlir")
        },
        "kernel": describe(),
    }


def evolution(pe, options):
    """The common device contract of the warp and modax evolution stages."""
    encode, decode = interfaces(pe, Grid(options.rate))
    waves = np.asarray(pe.k_axis_perturbations)

    @jax.jit
    def run(z, dz):
        physical = encode(z, dz)
        # The pilot always has two rows. The accepted chains may have any batch size.
        history, status, _ = solve(waves, physical[0].shape[1], options)(*physical)
        pt, dpt = decode(history, physical[-1], z, dz)
        return pt, dpt, status

    return run


class ModaxEndpoint(Endpoint):
    """Same inputs, validation, spectral projection and derivatives as Endpoint."""

    def __init__(
        self,
        rows,
        rate,
        variant,
        projection,
        atomic_rates=False,
        *,
        max_directions_per_thread=None,
        drop_frozen=None,
        precision="double",
    ):
        base = settings(variant, rate, precision=precision)
        self.options = replace(
            base,
            max_directions_per_thread=max_directions_per_thread,
            drop_frozen=base.drop_frozen if drop_frozen is None else drop_frozen,
        )
        super().__init__(rows, rate, projection=projection, atomic_rates=atomic_rates)

    def bind(self, diff):
        evolve = evolution(self.model.PE, self.options)
        project = projector(self.model.SS, diff, self.projection.radial, self.projection.support)
        self.stages[diff] = evolve, project
