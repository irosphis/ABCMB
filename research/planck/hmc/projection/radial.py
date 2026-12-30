"""Fuse ABCMB's moving radial integrals and selected physical directions on the GPU."""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import bessel
from abcmb.utils.batching import jvp_stage, pad_directions
from research.planck.hmc.operator.device.binding import cuda_unit, register
from . import debye_pair
from .panels import PANELS
from .angular import from_nodes
from .local import initial_values, KNOTS
from .options import PAIRED, RECIPROCAL
from .support import lengths, macros, window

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


def polarization_stops(fields):
    """First time beyond all nonzero quadrupole and E sources for each wave.

    Reduce the primal and every active direction together. A derivative
    of a zero source can still be nonzero. Nonfinite entries are active.
    """
    if fields.ndim != 5 or fields.shape[2] != 4 or not all(fields.shape):
        raise ValueError("Expected nonempty (column, batch, source, time, wave) fields")
    time = jnp.arange(1, fields.shape[3]+1, dtype=jnp.int32)
    used = jnp.any(fields[:, :, 2:] != 0., axis=(0, 2))
    return jnp.max(jnp.where(used, time[None, :, None], 0), axis=1)


def radial_source(columns, precision=None, support="full"):
    if columns not in (1, 2, 5):
        raise ValueError("Use one primal column with zero, one or four tangent columns")
    kernel = f"constexpr int COLS = {columns};\n" + (HERE/"radial.cu").read_text()
    prefix = macros(support)
    if precision is None:
        return prefix+kernel, prefix
    panel = PANELS.get(precision)
    if precision in PAIRED or panel:
        grid = panel.grid if panel else debye_pair.layout(precision)
        knots = panel.knots if panel else grid.knots
        defines = (f"#define LOCAL_DEGREE {grid.degree}\n"
                   f"#define LOCAL_KNOTS {knots}\n"
                   f"#define PAIR_WIDTH {grid.width}\n"
                   f"#define PAIR_LIMIT {debye_pair.LIMIT}\n")
        if precision in RECIPROCAL or panel:
            defines += "#define PAIR_INVERSE 1\n"
        if grid.mixed_branch:
            defines += "#define PAIR_CROSSING 1\n"
        if precision in ("ordered64", "spin64"):
            defines += "#define PAIR_PHASES 1\n"
        if precision == "spin64":
            defines += "#define SPIN_WINDOW 1\n"
        if precision != "paired64":
            defines += f"#define PAIR_TILE {grid.tile}\n"
        sample_type, ffi_type = "double", "F64"
        if panel:
            defines += (f"#define PANEL_LEAD {panel.leading}\n"
                        f"#define PANEL_PAIRS {panel.pairs}\n")
            if panel.compact:
                defines += "#define PANEL_COMPACT 1\n"
                sample_type, ffi_type = "unsigned long long", "U64"
        local = (HERE/("panels.cu" if panel else "debye_pair.cu")).read_text()
        kernel = kernel.replace("#ifndef HOST_CHECK", local+"\n#ifndef HOST_CHECK")
        return (prefix+defines+f"using LocalReal = {sample_type};\n"+kernel,
                prefix+defines+f"constexpr auto local_type = ffi::DataType::{ffi_type};\n")
    if precision not in ("float32", "float64"):
        raise ValueError("Expected float32 or float64 local Bessel precision")
    single = precision == "float32"
    defines = f"#define LOCAL_DEGREE {8 if single else 10}\n#define LOCAL_KNOTS {KNOTS}\n"
    header = defines+"using LocalReal = "+("float" if single else "double")+";\n"
    dtype = "F32" if single else "F64"
    binding = defines+f"constexpr auto local_type = ffi::DataType::{dtype};\n"
    local = (HERE/"local.cu").read_text()
    kernel = kernel.replace("#ifndef HOST_CHECK", local+"\n#ifndef HOST_CHECK")
    return prefix+header+kernel, prefix+binding


def translation_unit(columns, precision=None, support="full"):
    kernel, binding = radial_source(columns, precision, support)
    handler = (HERE/"radial.cc").read_text().replace("@COLS@", str(columns))
    return cuda_unit("radial", kernel, binding+handler)


def make_call(columns, precision=None, support="full"):
    target = register(translation_unit(columns, precision, support))
    knots = debye_pair.layout(precision).knots if precision in PAIRED else KNOTS
    dtype = "float64" if precision in PAIRED else precision
    if precision in PANELS:
        panel = PANELS[precision]
        knots = panel.knots
        dtype = "uint64" if panel.compact else "float64"

    def launch(fields, chi, waves, specs, table, *samples, ends=None):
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
        elif (len(samples) != 1 or samples[0].shape != (levels, knots, 2)
              or samples[0].dtype != jnp.dtype(dtype)):
            raise ValueError("Invalid local radial data")
        dest = jax.ShapeDtypeStruct((columns, batch, 2, levels, width), fields.dtype)
        if support == "full":
            if ends is not None:
                raise ValueError("The full projection has no late-time cutoff")
            extra = ()
        else:
            if ends is None or ends.shape != (batch,) or ends.dtype != jnp.int32:
                raise ValueError("Expected int32 time limits per cosmology")
            extra = (ends,)
        if precision == "spin64":
            extra = (*extra, polarization_stops(fields))
        reciprocal = precision in RECIPROCAL or precision in PANELS
        if reciprocal:
            inv_chi = jnp.reciprocal(jnp.where(chi[:1] > 0, chi[:1], 1.))
            args = fields, jnp.concatenate((chi, inv_chi)), waves, specs, table
        out = jax.ffi.ffi_call(target, dest, vmap_method="sequential")(*args, *samples, *extra)
        if samples:
            valid = jnp.all(chi[0, :, 1:] <= chi[0, :, :-1], axis=1)
            if reciprocal:
                valid &= jnp.all(jnp.isfinite(chi[0]) & (chi[0] > 0.), axis=1)
                valid &= jnp.all(jnp.isfinite(waves) & (waves > 0.))
            out = jnp.where(valid[None, :, None, None, None], out, jnp.nan)
        if ends is not None:
            valid = (0 <= ends) & (ends <= times)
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


def projector(ss, diff, precision=None, support="full", *, source=weighted, lensing=from_nodes, optical=None):
    """Project on the moving grid. Supply precomputed radial and angular geometry."""
    launch = make_call(5 if diff else 1, precision, support)
    active = np.array([True]*4 + [False]*2)

    def sources(pt, bg, params):
        values, chi = jax.vmap(lambda a, b, c: source(ss, a, b, c))(pt, bg, params)
        if support != "full":
            weights = jax.vmap(lambda t: window(t, ss.k_axis_transfer, support))(pt.lna[:, :-1])
            values = values*weights[:, None, :, :]
        return values, chi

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
        ends = None if support == "full" else lengths(pt.lna[:, :-1])
        tr = launch(*inputs, ss.k_axis_transfer, *data, ends=ends)

        def lens(transfer, table, bg, params):
            raw = node_spectra(ss, transfer, params)
            tt, te, ee, _, bb = lensing(ss, angular, raw, table, bg, params)
            return jnp.pad(jnp.stack((tt, ee, bb, te)), ((0, 0), (2, 0))) * (2.7255e6)**2

        tangent = None if dz is None else (
            pad_directions(tr[1:], active), pad_directions(dpt, active),
            pad_directions(dz[0], active), dp)
        if optical is not None:
            return optical(angular, (tr[0], pt, *z), tangent)
        return jvp_stage(jax.vmap(lens), (tr[0], pt, *z), tangent)

    return project
