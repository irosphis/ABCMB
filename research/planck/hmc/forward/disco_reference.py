"""Standalone forward-only timing reference. ABCMB never imports this module."""

import argparse
from importlib.metadata import version
from pathlib import Path

from discoeb import LCDM_MNU, solve_eb
from discocmb import (Grid, LineOfSightSources, cmb_power_spectrum, error_weights,
                      lensed_spectra, transfer_functions)
import jax
import jax.numpy as jnp
import numpy as np

from common import measured, save, snapshot

MODEL = LCDM_MNU.with_settings(RSA=1)
WEIGHTS = error_weights(MODEL)


def cosmology(x):
    wb, wc, h, z, logA, tilt = x
    return MODEL.from_density_parameters(
        Omega_m=(wb + wc) / h**2, Omega_b=wb / h**2, H_0=100.0 * h,
        A_s=1e-10 * jnp.exp(logA), n_s=tilt, k_p=0.05, T_cmb=2.7255,
        Y_He=0.2454006, z_re=z, N_eff=2.046, N_mnu=1, m_nu=0.06,
    )


def sources(grid, rows):
    return solve_eb([cosmology(x) for x in rows], grid.k_values, grid.a_save,
                    extra=[LineOfSightSources], keep=[LineOfSightSources.keep],
                    error_weights=WEIGHTS)


def project(grid, rows, src):
    cl, _ = cmb_power_spectrum(transfer_functions(src, grid), [cosmology(x) for x in rows])
    result = lensed_spectra(cl, grid)
    cube = jnp.stack((result.tt, result.ee, result.bb, result.te), axis=1)
    return cube[:, :, :2509].at[:, :, :2].set(0) * (2.7255e6)**2


@jax.jit
def forward(grid, rows):
    return project(grid, rows, sources(grid, rows))


def run(inputs, out):
    assert jax.config.x64_enabled
    with np.load(inputs) as data:
        x = data["rows"][:, :, :6].copy()
        # The reference accepts a midpoint redshift. Use the value ABCMB
        # derived from the input optical depth for each specific cosmology.
        x[:, :, 3] = data["z_reion"]
    assert x.shape == (5, 2, 6)
    grid, setup = measured(lambda: Grid.from_fiducial(
        cosmology(np.array([0.02237, 0.12, 0.674, 7.67, np.log(21.), 0.9649])),
        extrapolate_above=1.2))
    result = dict(device=jax.devices()[0].device_kind, jax=jax.__version__,
                  packages={p: version(p) for p in ("disco-eb", "disco-cmb", "modax-solvers",
                                                     "numba-enzyme-cuda")},
                  modes=len(grid.k_values), times=len(grid.a_save), transfer_modes=len(grid.k_fine),
                  ell_nodes=len(grid.ells), lmax=int(grid.ells[-1]), setup_s=setup,
                  operator_MiB=sum(a.nbytes for a in jax.tree.leaves(grid)) / 2**20, batches=[])
    assert result["lmax"] >= 2508
    print("Reference grid", result, flush=True)
    snapshot(out, result)
    rows = [jax.device_put(v) for v in x]
    solve, projection = jax.jit(sources), jax.jit(project)
    for i, row in enumerate(rows):
        cube, full = measured(forward, grid, row)
        src, ode = measured(solve, grid, row)
        split, los = measured(projection, grid, row, src)
        assert cube.shape == (2, 4, 2509)
        save(out, f"pair_{i}", input=row, c=cube, split=split)
        timing = dict(fused_s=full, ode_s=ode, projection_s=los,
                      max_abs_split=float(jnp.max(jnp.abs(split - cube))))
        print("Reference", i, timing, flush=True)
        result["batches"].append(timing)
        snapshot(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    run(opts.inputs, opts.out)
