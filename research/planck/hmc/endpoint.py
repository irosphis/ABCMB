"""Synchronized direct scalar LCDM solves for the Planck sampling driver."""

import time

import jax
import numpy as np

from boltzmann import host_background, prepare, stages
from projection.angular import geometry
from projection.options import Projection
from projection.radial import projector, radial_data
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.options import Evolution
from research.planck.hmc.operator.device.stages import cuda_evolution


def timed(fn, *args, **kwargs):
    jax.block_until_ready((args, kwargs))
    start = time.perf_counter()
    result = jax.block_until_ready(fn(*args, **kwargs))
    return result, time.perf_counter()-start


class Endpoint:
    """Fixed shape within each of two stages, differentiated or value only."""

    def __init__(self, rows, rate=512, evolution=Evolution(), projection=Projection(),
                 atomic_rates=False, *, external_ode=False, node_design=None):
        self.gpu = jax.devices()[0]
        if self.gpu.platform != "gpu" or not jax.config.x64_enabled:
            raise RuntimeError("The direct endpoint requires CUDA and x64")
        model = prepare(rows, grid="sparse", implicit_jvp="shared",
                        indexed_saves=True, compact_history=True, row_major=True,
                        external_ode=external_ode, node_design=node_design)
        if atomic_rates:
            with jax.default_device(jax.devices("cpu")[0]):
                from atomic_rates import specialize
                model = specialize(model)
        self.model = model
        self.rate = rate
        self.evolution = evolution
        self.projection = projection
        self.external_ode = external_ode
        _, (background, _, _) = stages(model, map_recombination=True, external_ode=external_ode)
        self.host_values = background
        self.background = host_background(background, self.gpu)
        self.angular = geometry(model.SS, fraction=projection.fraction, precision=projection.angular)
        self.table = radial_data(model.SS, projection.radial)
        self.samples = model.PE.specs["n_lna_PE"]
        self.stages = {}
        self.setup = {}

    def bind(self, diff):
        if self.external_ode:
            raise ValueError("An external endpoint owns its own evolution kernel")
        model = self.model
        evolve = cuda_evolution(model.PE, Grid(self.rate), 4 if diff else 0, True,
                                self.evolution)
        project = projector(model.SS, diff, self.projection.radial, self.projection.support)
        self.stages[diff] = evolve, project

    def compute(self, x, diff=False):
        if diff not in self.stages:
            _, self.setup["dual" if diff else "primal"] = timed(self.bind, diff)
        evolve, project = self.stages[diff]
        if x.shape[1] != 6 or x.devices() != {self.gpu}:
            raise ValueError("Expected six cosmological coordinates on the selected GPU")
        (z, dz, dp), bg = timed(self.background, x, diff)
        (pt, dpt, status), pe = timed(evolve, z, dz)
        stats = np.asarray(status)
        if np.any(stats[..., 0]) or np.any(stats[..., 3] != self.samples):
            failures = (stats[..., 0] != 0) | (stats[..., 3] != self.samples)
            where = np.argwhere(failures)[:10]
            indices = np.column_stack((where, stats[failures][:10]))
            raise ArithmeticError(f"Invalid [chain, mode, code, trials, rejects, saves] {indices}")
        (c, jac), cl = timed(project, self.table, z, dz, dp, pt, dpt, self.angular)
        if c.shape != (len(x), 4, 2509) or c.devices() != {self.gpu}:
            raise RuntimeError("Invalid lensed TT EE BB TE output")
        if diff and (jac.shape != (6, *c.shape) or jac.devices() != {self.gpu}):
            raise RuntimeError("Invalid spectral Jacobian")
        counts = np.array([stats[..., 1].sum(), stats[..., 2].sum(), stats[..., 1].max()])
        return c, jac, counts, np.array([bg, pe, cl])
