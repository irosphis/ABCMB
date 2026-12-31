"""Compare a physical save hook and the full compact-history route on the same ABCMB input."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from atomic_rates import specialize
from boltzmann import prepare
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from . import evolution, source_moments, source_tiles
from .measure import inputs
from .step_limit import describe
from .thermal_values import producer


class ChannelSpectrum:
    """Feed the four fields into ABCMB's own optical integrals and linear lensing.

    The upstream solver normally reads each species separately. The projected
    result needs only A+B/k^2, k*C and the two polarization combinations
    after interpolation. Keep all of ABCMB's original integration weights.
    """

    def __init__(self, ss):
        self.ss = ss

    def __getattr__(self, name):
        return getattr(self.ss, name)

    def Cl_one_ell(self, *args):
        return type(self.ss).Cl_one_ell(self, *args)

    def _transfer_sources(self, pt, bg, params):
        from abcmb.utils import quadrature
        from projection.channels import combine

        self_ss = self.ss
        if self_ss.ksets is None:
            raise ValueError("Expected the sparse ABCMB wavenumber grid")
        times = pt.lna[:-1]
        if self_ss.recomb_lna_grid is None:
            step = pt.lna[-1] - pt.lna[-2]
            weights = jnp.full_like(times, step).at[0].set(0.5 * step)
        else:
            t0, w0, _, bp, jc = self_ss.recomb_lna_grid
            weights = quadrature.shifted_grid_weights(t0, w0, bp, jc, pt.lna)[:-1]
        fine = pt.optical_sources[..., : self_ss.n_k_cmb] @ self_ss.k_node_matrix.T
        fields = combine(fine, self_ss.k_axis_transfer, self_ss.scale_pol)
        return tuple(fields), bg.aH(times, params), bg.tau(times), weights, bg.tau0


def projection(ss, decode, compact):
    """Use the moving radial grid and ABCMB's Wigner sum, also on CPU."""
    model = ChannelSpectrum(ss) if compact else ss

    def one(bundle):
        table, bg, params = bundle
        cls = type(ss).get_Cl(model, table, bg, params)
        raw = jnp.stack([cls[i] for i in (0, 2, 4, 1)])
        return jnp.pad(raw, ((0, 0), (2, 0))) * (2.7255e6) ** 2

    @jax.jit
    def run(h, times, z):
        pt, _ = decode(h, times, z, None)
        return jax.lax.map(one, (pt, *z))

    return run


def measure(func, *args):
    t = perf_counter()
    output = jax.block_until_ready(func(*args))
    return output, perf_counter() - t


def errors(a, b):
    a, b = map(np.asarray, (a, b))
    delta = np.abs(b - a)
    if a.shape != b.shape or not np.isfinite(delta).all():
        raise ArithmeticError("Invalid paired results")
    return dict(
        absolute_max=float(delta.max()),
        scaled_max=float(np.max(delta / (1 + np.abs(a)))),
        relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(a)),
    )


def setup(rows):
    return specialize(
        prepare(
            rows,
            grid="sparse",
            implicit_jvp="shared",
            indexed_saves=True,
            compact_history=True,
            row_major=True,
            external_ode=True,
        )
    )


def compare_scores(data, model, rows, times, z, arms):
    from target import build_target

    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    _, _, _, score, _ = build_target(data, spec)
    results = []
    cost = []
    for compact, (h, decoder) in enumerate(arms):
        f = projection(model.SS, decoder, compact)
        cls, dt = measure(f, h, times, z)
        parts, wall = measure(score, rows, cls)
        if cls.shape != (len(rows), 4, 2509) or not np.isfinite(parts).all():
            raise ArithmeticError("Invalid Planck comparison")
        cost.append(dict(cold_sky_s=dt, score_s=wall))
        results.append((np.asarray(cls), np.asarray(parts)))
        print("Planck", compact, dt, wall, np.asarray(parts), flush=True)
    (a, pa), (b, pb) = results
    powers = {
        name: errors(x, y)
        for name, x, y in zip(
            ("TT", "EE", "BB", "TE"), a.transpose(1, 0, 2), b.transpose(1, 0, 2), strict=True
        )
    }
    np.testing.assert_allclose(pa, pb, rtol=0, atol=1.0e-6)
    np.testing.assert_array_equal(pa[:, 2:], pb[:, 2:])
    return dict(
        components=["Plik", "Commander", "SimAll", "prior"],
        parts=pa.tolist(),
        delta=(pb - pa).tolist(),
        spectra=powers,
        cold=cost,
        lens_reconstruction=False,
    )


def check(standard, direct, emitted):
    a, s, w = standard
    b, t, v = direct
    np.testing.assert_array_equal(s, t)
    np.testing.assert_array_equal(w, v)
    if (np.asarray(t[..., 0]) != 0).any() or (np.asarray(t[..., 3]) != b.shape[3]).any():
        raise ArithmeticError("Failed physical integration")
    if b.shape != (*a.shape[:-1], 5) or a.shape[-1] != 25:
        raise ArithmeticError("Unexpected observer layout")
    ref, out = map(np.asarray, (emitted, b))
    np.testing.assert_array_equal(out[..., -1, :4], 0.0)
    names = ("temperature", "velocity", "dipole", "polarization", "matter")
    channels = {label: errors(ref[..., i], out[..., i]) for i, label in enumerate(names)}
    if max(r["relative_l2"] for r in channels.values()) > 1.0e-10:
        raise ArithmeticError(channels)
    return dict(
        channels=channels,
        mode_count=int(t[..., 0].size),
        saved=int(t[..., 3].sum()),
        steps=np.asarray(v, dtype=np.int64).sum(axis=(0, 1)).tolist(),
        same_work=True,
        same_status=True,
        history_bytes=[a.nbytes, b.nbytes],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--data", type=Path, help="Also compare lensed spectra and the full Planck target"
    )
    p.add_argument("--repeat", type=int, default=2)
    args = p.parse_args()
    kernel = describe()
    if not kernel.get("physical_sources") or args.repeat < 1 or not jax.config.x64_enabled:
        raise ValueError("Use the isolated FP64 source overlay and at least one warm pair")
    rows = jnp.asarray(next(inputs())[1])
    model, setup_s = measure(setup, rows[:, :6])
    k = model.PE.k_axis_perturbations
    opts = evolution.Options(compact=True, early_system=True, drop_frozen=True)
    host = producer(model, "opacity", thermal_lu=True)
    (z, _, _), thermal_s = measure(host, rows[:, :6], False)
    encode, decoder = interfaces(model.PE, Grid())
    physical, encode_s = measure(encode, z, None)
    times = physical[-1]
    standard = jax.jit(evolution.solve(k, len(rows), opts))
    direct, decode5 = source_moments.build(model.PE, model.SS, len(rows), opts)
    fused = jax.jit(direct)
    emitter = jax.jit(source_tiles.emitter(model.PE, model.SS))
    _, weights_s = measure(
        jax.jit(lambda t, b: source_moments.constants(model.PE, model.SS, t, b)), times, z
    )
    device = jax.devices()[0]
    record = dict(
        kernel=kernel,
        device=device.device_kind,
        platform=device.platform,
        versions={
            name: version(name) for name in ("jax", "jaxlib", "modax-solvers", "numba", "hyrexy")
        },
        parameters=np.asarray(rows[:, :6]).tolist(),
        options=asdict(opts),
        setup_s=setup_s,
        thermal_s=thermal_s,
        encode_s=encode_s,
        observer_cold_s=weights_s,
        trials=[],
    )
    for i in range(args.repeat + 1):
        elapsed = {}
        for method in ("compact", "direct") if i % 2 == 0 else ("direct", "compact"):
            if method == "compact":
                ref, elapsed["solve_s"] = measure(standard, *physical)
                saved, elapsed["emit_s"] = measure(emitter, ref[0], times, k, z, None)
            else:
                new, elapsed["direct_s"] = measure(fused, *physical, z, None)
        if any(t.devices() != {device} for t in (*ref, *new, saved)):
            raise RuntimeError("Unexpected device transfer")
        record["audit"] = check(ref, new, saved)
        record["trials"].append(elapsed)
        print("Cold" if not i else "Warm", elapsed, flush=True)
    record["peak_bytes"] = (device.memory_stats() or {}).get("peak_bytes_in_use")
    if args.data:
        record["planck"] = compare_scores(
            args.data, model, rows, times, z, ((ref[0], decoder), (new[0], decode5))
        )
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
