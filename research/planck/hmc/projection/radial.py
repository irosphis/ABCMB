"""Fuse ABCMB's moving radial integrals and four physical directions on the GPU."""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import bessel
from abcmb.utils.batching import jvp_stage, pad_directions
from research.planck.hmc.operator.device.binding import cuda_unit, register
from .angular import from_nodes
from .local import initial_values, KNOTS

HERE = Path(__file__).resolve().parent


def radial_data(ss, precision=None):
    if not jax.config.x64_enabled or not ss.use_bessel_tables:
        raise ValueError("This implementation requires the FP64 ABCMB radial tables")
    idx = ss.lensing_ells_indices
    ell = bessel.table_ells(idx).astype(jnp.float64)
    values = jnp.stack([getattr(bessel, f"phi{i}_tab")[:, idx].T for i in range(3)], axis=1)
    limits = (getattr(bessel, f"xphi{i}_tab")[side, idx] for i in range(3) for side in (0, -1))
    norm = jnp.sqrt(3./8.*(ell+2.)*(ell+1.)*ell*(ell-1.))
    specs = jnp.stack([ell, norm, *limits], axis=1)
    if precision is None:
        return specs, values
    samples = jax.device_put(initial_values(specs, precision), specs.device)
    return specs, values, samples


def radial_source(columns, precision=None):
    if columns not in (1, 5):
        raise ValueError("Use one primal column with zero or four tangent columns")
    kernel = f"constexpr int COLS = {columns};\n" + (HERE/"radial.cu").read_text()
    if precision is None:
        return kernel, ""
    if precision not in ("float32", "float64"):
        raise ValueError("Expected float32 or float64 local Bessel precision")
    single = precision == "float32"
    defines = f"#define LOCAL_DEGREE {8 if single else 10}\n#define LOCAL_KNOTS {KNOTS}\n"
    header = defines+"using LocalReal = "+("float" if single else "double")+";\n"
    dtype = "F32" if single else "F64"
    binding = defines+f"constexpr auto local_type = ffi::DataType::{dtype};\n"
    local = (HERE/"local.cu").read_text()
    return header+kernel.replace("#ifndef HOST_CHECK", local+"\n#ifndef HOST_CHECK"), binding


def translation_unit(columns, precision=None):
    kernel, binding = radial_source(columns, precision)
    handler = (HERE/"radial.cc").read_text().replace("@COLS@", str(columns))
    return cuda_unit("radial", kernel, binding+handler)


def make_call(columns, precision=None):
    target = register(translation_unit(columns, precision))

    def launch(fields, chi, waves, specs, table, *samples):
        args = fields, chi, waves, specs, table
        if any(a.dtype != jnp.float64 for a in args):
            raise TypeError("Use only FP64 inputs with the native CUDA projection")
        nc, batch, channels, times, width = fields.shape
        levels = specs.shape[0]
        if (nc != columns or channels != 4 or chi.shape != (nc, batch, times)
                or waves.shape != (width,) or specs.shape != (levels, 8)
                or table.ndim != 3 or table.shape[:2] != (levels, 3)):
            raise ValueError("Inconsistent radial input grid")
        if precision is None:
            if samples:
                raise ValueError("The native Debye path takes no local samples")
        elif (len(samples) != 1 or samples[0].shape != (levels, KNOTS, 2)
              or samples[0].dtype != jnp.dtype(precision)):
            raise ValueError("Invalid local radial data")
        dest = jax.ShapeDtypeStruct((columns, batch, 2, levels, width), fields.dtype)
        out = jax.ffi.ffi_call(target, dest, vmap_method="sequential")(*args, *samples)
        if samples:
            valid = jnp.all(chi[0, :, 1:] <= chi[0, :, :-1], axis=1)
            out = jnp.where(valid[None, :, None, None, None], out, jnp.nan)
        return out

    return launch


def weighted(ss, pt, bg, params):
    fields, ah, tau, weights, tau0 = ss._transfer_sources(pt, bg, params)
    return jnp.stack(fields) * (weights/ah)[None, :, None], tau0-tau


def node_spectra(ss, transfers, p):
    tt, ee = transfers
    k = ss.k_axis_transfer
    power = 4.*jnp.pi*p["A_s"]*(k/ss.k_pivot)**(p["n_s"]-1.)/k
    return jnp.trapezoid(jnp.stack((tt*tt, tt*ee, ee*ee))*power, k, axis=-1)


def projector(ss, diff, precision=None):
    """Project on the moving grid. Supply precomputed radial and angular geometry."""
    launch = make_call(5 if diff else 1, precision)
    active = np.array([True]*4 + [False]*2)

    def sources(pt, bg, params):
        return jax.vmap(lambda a, b, c: weighted(ss, a, b, c))(pt, bg, params)

    @eqx.filter_jit
    def project(data, z, dz, dp, pt, dpt, angular):
        if (dz is None) == diff or angular is None:
            raise ValueError("Mismatched tangent configuration or missing angular geometry")
        args, dots = jvp_stage(sources, (pt, *z), None if dz is None else (dpt, *dz))
        if dz is None:
            inputs = tuple(a[None] for a in args)
        else:
            inputs = tuple(jnp.concatenate((a[None], da), axis=0)
                           for a, da in zip(args, dots, strict=True))
        tr = launch(*inputs, ss.k_axis_transfer, *data)

        def lens(transfer, table, bg, params):
            raw = node_spectra(ss, transfer, params)
            tt, te, ee, _, bb = from_nodes(ss, angular, raw, table, bg, params)
            return jnp.pad(jnp.stack((tt, ee, bb, te)), ((0, 0), (2, 0))) * (2.7255e6)**2

        tangent = None if dz is None else (
            pad_directions(tr[1:], active), pad_directions(dpt, active),
            pad_directions(dz[0], active), dp)
        return jvp_stage(jax.vmap(lens), (tr[0], pt, *z), tangent)

    return project
