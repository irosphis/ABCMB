"""Compare the perturbation and projection precision switches on identical physical inputs."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .measure import begin, digest, measured, save, snapshot
from .paired import positions
from .wide import block, instrument


def batches(path, names, stride):
    """Subsample pairs of successive rounds, preserving chain IDs and the first eight rows."""
    if stride not in (1, 2, 4, 8):
        raise ValueError("Use all, half, one quarter or one eighth of the paired rounds")
    rounds, x, recorded = positions(path, len(names), 8)
    if x.shape != (48, 8, 27) or len(rounds) != 96:
        raise ValueError("Expected the posterior fixture of 96 rounds by four chains")
    return rounds.reshape(-1, 2)[::stride].ravel(), x[::stride], recorded[::stride]


def scoring(ss, decode, force, options, table, angles):
    from projection.radial import projector
    from score import pullback

    project = projector(ss, True, options.radial, options.support)

    def score(x, h, t, z, dz, dp):
        pt, dpt = decode(h, t, z, dz)
        c, jac = project(table, z, dz, dp, pt, dpt, angles)
        parts, gx, gc = force(x, c)
        return dict(c=c, jac=jac, parts=parts, grad=pullback(gx, gc, jac))

    return score


def run(args):
    import modax
    from endpoint import Endpoint
    from lowe_force import LowEForce
    from projection.angular import geometry
    from projection.options import Projection
    from projection.radial import radial_data
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces
    from score import make_force, pullback
    from target import build_target

    from .evolution import solve
    from .live import settings
    from .step_limit import describe

    precision = args.precision
    modax.set_precision(precision)
    log = begin(args.out, args.precision, ["modax-solvers", "numba-enzyme-cuda"])
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, scale, score, _ = build_target(args.data, spec)
    smooth = make_force(score)
    lowe = LowEForce.read(args.data, names)
    ids, x, recorded = batches(args.positions, names, args.stride)
    opts = replace(
        settings("reduced", precision=precision),
        scan_phases=True,
        split_quotients=precision == "single",
        max_directions_per_thread=1,
        lu="fp64" if args.precision == "double" else "fp32",
        wave_tiles=args.wave_tiles,
    )
    log.update(
        names=names,
        scales=np.asarray(scale).tolist(),
        options=asdict(opts),
        kernel=describe(),
        rounds=ids.tolist(),
        input_sha256=digest(x),
        batch=8,
        components=["Plik", "Commander", "SimAll", "prior"],
        lens_reconstruction=False,
        projection_batch=2,
        layout={},
        completed=0,
    )
    if log["kernel"]["max_step"] != 0.03:
        raise ValueError("Expected the isolated step ceiling")
    snapshot(args.out, log)
    solver, log["model_s"] = measured(Endpoint, jnp.asarray(x[0, :2, :6]))
    pe, ss = solver.model.PE, solver.model.SS
    log["wave_sha256"] = digest(pe.k_axis_perturbations)
    encode, decode = interfaces(pe, Grid())
    fn = jax.jit(solve(np.asarray(pe.k_axis_perturbations), 8, opts))
    evolve = instrument(fn, log["layout"])
    mixed = Projection("float32", 0.125, "float32", "full")
    log["projection"] = dict(full=solver.projection.options(), mixed=mixed.options())
    start = time.perf_counter()
    context = (
        radial_data(ss, mixed.radial),
        geometry(ss, fraction=mixed.fraction, precision=mixed.angular),
    )
    jax.block_until_ready(context)
    log["mixed_setup_s"] = time.perf_counter() - start
    project = dict(
        full=scoring(ss, decode, smooth, solver.projection, solver.table, solver.angular),
        mixed=scoring(ss, decode, smooth, mixed, *context),
    )
    snapshot(args.out, log)

    def prepare(y, dual):
        z, dz, dp = solver.background(y[:, :6], dual)
        return encode(z, dz), (z, dz, dp)

    @jax.jit
    def guide(y, c, jac):
        return pullback(*lowe.kick(y, c), jac)

    for i, (rows, source) in enumerate(zip(x, recorded, strict=True)):
        y = jax.block_until_ready(jnp.asarray(rows))
        previous = None
        # Rerun the entire solve for each projection. Each wall time measures a physical call.
        for tag in ("full", "mixed") if i % 2 == 0 else ("mixed", "full"):
            started = time.time()
            result, record = block(y, True, prepare, evolve, project[tag])
            record.update(start=started, end=time.time())
            if any(a.devices() != {solver.gpu} for a in result.values()):
                raise RuntimeError("All solved arrays must be on GPU")
            jac = result.pop("jac")
            if jac.shape != (6, 8, 4, 2509) or not bool(jnp.isfinite(jac).all()):
                raise ArithmeticError("Incomplete physical Jacobian")
            # Exclude the extra lowE diagnostic and all transfers to the archive from timing.
            result["secant"] = guide(y, result["c"], jac)
            # Re-read the calibrated EE table and require agreement with the true score.
            bins = np.floor(
                np.asarray(result["c"])[:, 1, lowe.multipoles]
                * lowe.factor
                / rows[:, lowe.calibration, None] ** 2
            ).astype(np.int32)
            if (bins < 0).any() or (bins >= lowe.table.shape[1]).any():
                raise ValueError("Outside the raw SimAll table")
            lookup = lowe.table[np.arange(len(lowe.factor)), bins].sum(-1)
            np.testing.assert_allclose(lookup, result["parts"][:, 2], rtol=0, atol=1e-9)
            result["bins"] = bins
            status = np.asarray(result["stats"])
            if previous is not None:
                np.testing.assert_array_equal(previous, status)
            previous = status
            key = f"{tag}_{i:03d}"
            save(args.out, key, recorded=source, **result)
            if i == 0:
                for j in (0, 4):
                    save(args.out, f"columns_{tag}_{j}", jac=jac[:, j : j + 4])
            log["calls"][key] = record
            del result, jac
        log["completed"] += 1
        snapshot(args.out, log)
        print(
            "Physical force pairs",
            args.precision,
            i + 1,
            len(x),
            *(round(log["calls"][f"{k}_{i:03d}"]["total_s"], 3) for k in ("full", "mixed")),
            flush=True,
        )
    log["end"] = time.time()
    snapshot(args.out, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("positions", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--precision", choices=("double", "single"), required=True)
    p.add_argument("--stride", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--wave-tiles", type=int, default=1)
    run(p.parse_args())
