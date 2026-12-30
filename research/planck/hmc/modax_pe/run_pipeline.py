"""Fold CPU recombination, windowed perturbations and the shared projection into one physical score."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline
from .force_pairs import batches
from .measure import begin, digest, measured, save, snapshot
from .stream import paired_background


def selected_batches(path, names, count):
    """Select matching round IDs, physical rows and all three recorded score components."""
    ids, rows, recorded = batches(path, names, 1)
    if not 6 <= count <= len(rows):
        raise ValueError("Expected at least six matched batches")
    return ids[: 2 * count], rows[:count], recorded[:count]


def run(args):
    import modax
    from boltzmann import stages
    from endpoint import Endpoint
    from lowe_force import LowEForce
    from projection import lens_map, long_waves, shared_sky
    from projection.options import Projection
    from score import make_force, pullback
    from target import build_target

    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces

    from .evolution import solve
    from .live import settings
    from .step_limit import describe

    modax.set_precision(args.precision)
    log = begin(args.out, args.precision, ["modax-solvers", "numba-enzyme-cuda"])
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, scale, score, _ = build_target(args.data, spec)
    force = make_force(score)
    guide = LowEForce.read(args.data, names)
    ids, x, recorded = selected_batches(args.positions, names, args.batches)
    device = jax.devices()[0]
    log.update(
        names=names,
        scales=np.asarray(scale).tolist(),
        rounds=ids.tolist(),
        input_sha256=digest(x),
        batch=8,
        projection_width=args.width,
        atomic_rates=True,
        components=["Plik", "Commander", "SimAll", "prior"],
        lens_reconstruction=False,
        kernel=describe(),
    )
    if log["kernel"]["max_step"] != 0.03:
        raise ValueError("Expected the ABCMB step ceiling")
    optical = Projection("float32", 0.125, "float32", "full")
    solver, log["model_s"] = measured(
        lambda y: Endpoint(y, projection=optical, atomic_rates=True),
        jnp.asarray(x[0, :2, :6]),
    )
    pe, ss = solver.model.PE, solver.model.SS
    model = solver.model
    if args.chain_kernel:
        from .saha import activate

        if args.groups or args.precision != "single" or log["kernel"].get("ordering") != "probe":
            raise ValueError("Use the paired ordering controls on the full single-precision batch")
        model = activate(model)
        log["chain_kernel"] = dict(
            late_tau=True,
            force_cells=4,
            saha_panels=True,
            workers=args.host_workers,
        )
    _, (native, _, _) = stages(
        model,
        map_recombination=True,
        late_tau=args.chain_kernel,
        integral_order=4 if args.chain_kernel else 0,
    )
    encode, decode = interfaces(pe, Grid())
    k = np.asarray(pe.k_axis_perturbations)
    opts = replace(
        settings("reduced", precision=args.precision),
        early_system=args.chain_kernel or log["kernel"].get("coupling") == "early_channels",
        scan_phases=True,
        split_quotients=args.precision == "single",
        max_directions_per_thread=1,
    )
    schedule = shared_sky.Schedule(
        radials=args.radial_families,
        bounded=args.bounded_sky,
        limber_moments=args.limber_moments or args.limber_blocks,
        angular_response=args.angular_response,
        wave_precision=args.wave_precision,
        reduce_waves=args.reduce_waves,
    )
    log["wave_sha256"] = digest(k)
    log["schedule"] = asdict(schedule)
    log["limber_blocks"] = args.limber_blocks
    log["projection"] = optical.options()
    snapshot(args.out, log)
    print("ABCMB model", log["model_s"], flush=True)

    @jax.jit
    def target(y, c, jac):
        if jac is None:
            return score(y, c), None
        parts, gx, gc = force(y, c)
        return parts, pullback(gx, gc, jac)

    @jax.jit
    def secant(y, c, jac):
        return pullback(*guide.kick(y, c), jac)

    def exercise(dual, config, static, sky, native_low=None):
        label = "dual" if dual else "value"
        d = log["calls"][label] = {}
        before = time.perf_counter()
        (cpu, unpack), d["background"] = paired_background(
            native,
            x[0, :, :6],
            dual=dual,
            split=True,
            workers=args.host_workers if args.chain_kernel else 1,
        )
        prep = pipeline.prepare_pairs(unpack, encode)

        def prepare(y):
            return cpu(y[:, :6])

        def on_device(host):
            return prep(jax.device_put(host, device))

        (physical, background), setup = measured(on_device, prepare(x[0]))
        d["initial_inputs_s"] = time.perf_counter() - before
        d["first_transfer_s"] = setup
        if not args.chain_kernel and args.host_workers > 1 and args.precision == "single":
            from .host_pairs import compare as compare_host

            (parallel, _), layout = paired_background(
                native, x[0, :, :6], dual=dual, split=True, workers=args.host_workers
            )
            d["host_pairs"] = dict(
                workers=args.host_workers,
                layout=layout,
                **compare_host(cpu, parallel, x[:6, :, :6]),
            )
        if config is None:
            if not dual:
                stamp = time.perf_counter()
                chi, measure = pipeline.geometry(ss, background[0], physical[-1])
                chunks, cache = shared_sky.build(ss, chi[0], measure[0], schedule)
                maps = lens_map.build(ss, compact=args.limber_blocks)
                small, native_low = long_waves.make(ss, cache.chi, schedule)
                static = jax.block_until_ready((cache, (solver.angular, maps), small))
                projected = shared_sky.projector(ss, chunks, schedule, native=native_low)
                sky = pipeline.projection(decode, projected, args.width)
                config = opts
                if args.groups:
                    caps = pipeline.host_plan(physical, k, args.groups, opts.rate)
                    config = replace(opts, save_windows=caps)
                log.update(
                    options=asdict(config),
                    blocks=chunks,
                    setup_s=time.perf_counter() - stamp,
                    low_modes=128,
                    low_ell_nodes=small[0].shape[0],
                    reference=x[0, 0, :6].tolist(),
                    radial_bytes=sum(a.nbytes for a in cache.tables),
                    fixed_bytes=sum(a.nbytes for a in jax.tree.leaves(static)),
                )
                save(args.out, "reference", chi=cache.chi, measure=cache.measure, k=k)
                print(
                    "Reference grid",
                    log["radial_bytes"],
                    config.save_windows,
                    flush=True,
                )
            else:
                raise ValueError("Missing frozen reference")
        del physical, background
        if args.integrated_score and dual:
            # The primal-only pass has no duplicate direction copies.
            # Preserve its regular dense-output cap and value implementation.
            config = replace(
                config,
                window_control=True,
                directed_control=True,
                storage_control=True,
                merge_saves=True,
            )
            log["physical_derivative_options"] = asdict(config)
        integrate = jax.jit(solve(k, 8, config))
        probe = jax.jit(lambda a: pipeline.inspect(a, k, config.save_windows, config.rate))

        def consume(y, host, kernel=integrate):
            x_device = jax.device_put(y, device)
            (physical, background), prep_s = measured(on_device, host)
            if config.save_windows:
                (counts, overflow), audit = measured(probe, physical)
            else:
                counts, overflow, audit = np.array([]), np.array([]), 0.0
            (h, status, work), ode = measured(kernel, *physical)
            times = physical[-1]
            del physical
            (c, jac), optics = measured(sky, h, times, background, static)
            del h
            (parts, grad), like = measured(target, x_device, c, jac)
            if work.shape[-1] not in (3, 4, 6):
                raise ValueError("Unknown per-trajectory counter layout")
            keep = dict(
                c=c, parts=parts, stats=status, work=work if work.shape[-1] == 6 else work[..., :3]
            )
            if work.shape[-1] == 4:
                keep["skipped"] = work[..., 3]
            if dual:
                keep.update(jac=jac, grad=grad)
            if any(v.devices() != {device} for v in keep.values()):
                raise RuntimeError("Result does not reside on the selected GPU")
            return keep, dict(
                transfer_s=prep_s,
                evolution_s=ode,
                projection_s=optics,
                score_s=like,
                audit_s=audit,
                counts=np.asarray(counts).tolist(),
                fallback=np.asarray(overflow).tolist(),
                peak_bytes=device.memory_stats()["peak_bytes_in_use"],
            )

        def check(result):
            stats = np.asarray(result["stats"])
            bad = (stats[..., 0] != 0) | (stats[..., 3] != 500)
            if np.any(bad):
                raise ArithmeticError(f"Invalid modes {np.argwhere(bad)[:10]}")
            if any(not np.isfinite(np.asarray(v)).all() for v in result.values()):
                raise ArithmeticError("Invalid history, distance, spectra or derivatives")
            if result["c"].shape != (8, 4, 2509) or result["parts"].shape != (8, 4):
                raise ValueError("Unexpected output layout")
            if dual and result["jac"].shape != (6, 8, 4, 2509):
                raise ValueError("Incomplete physical columns")

        prior = None
        for name, data, overlap in [
            ("first", x[:1], False),
            ("serial", x, False),
            ("overlap", x, True),
        ]:
            start = time.time()
            results, meta = pipeline.stream(data, prepare, consume, overlap=overlap)
            d[name] = dict(start=start, end=time.time(), **meta)
            print(label, name, len(data), meta["wall_s"], flush=True)
            for i, result in enumerate(results):
                check(result)
                if name == "serial":
                    values = {key: v for key, v in result.items() if key != "jac"}
                    if dual:
                        values["secant"] = secant(data[i], result["c"], result["jac"])
                        if i == 0:
                            for j in (0, 4):
                                save(
                                    args.out,
                                    f"columns_{j}",
                                    jac=result["jac"][:, j : j + 4],
                                )
                    save(
                        args.out,
                        f"{label}_{i:03d}",
                        rows=data[i],
                        recorded=recorded[i],
                        **values,
                    )
                if name == "overlap":
                    for field, v in result.items():
                        np.testing.assert_array_equal(v, prior[i][field])
            if name == "serial":
                prior = results
            if name == "overlap":
                d["identical"] = True
            snapshot(args.out, log)
        if args.integrated_score:
            from . import score_pipeline

            solve_score = score_pipeline.bind(on_device, integrate, sky, target, dual=dual)
            d["integrated"] = score_pipeline.run(
                x,
                prior,
                prepare,
                solve_score,
                static,
                device,
                out=args.out,
                label=label,
                recorded=recorded,
            )
            print(label, "integrated", d["integrated"]["overlap"]["wall_s"], flush=True)
            snapshot(args.out, log)
        elif dual and (args.chain_kernel or log["kernel"].get("jacobian") == "abcmb_affine"):
            from .regime_cost import profile

            log["pipeline_end"] = time.time()
            snapshot(args.out, log)
            profile(
                args.out,
                log,
                x,
                recorded,
                k,
                config,
                prepare,
                consume,
                check,
                prior,
                secant,
                affine=not args.chain_kernel,
                ordering=args.chain_kernel,
            )
        if dual and args.regimes and args.precision == "single":
            from .regime_cost import profile

            log.setdefault("pipeline_end", time.time())
            profile(
                args.out,
                log,
                x,
                recorded,
                k,
                config,
                prepare,
                consume,
                check,
                prior,
                secant,
            )

        def optical_inputs(y, integrate_history=integrate):
            physical, background = on_device(prepare(y))
            h, stats, _ = jax.block_until_ready(integrate_history(*physical))
            if not bool(jnp.all((stats[..., 0] == 0) & (stats[..., 3] == 500))):
                raise ArithmeticError("Incomplete histories in optical comparison")
            return h, physical[-1], background, static, jax.device_put(y, device)

        if dual and args.paired_debye and args.precision == "double":
            from . import tail_work

            log.setdefault("pipeline_end", time.time())
            snapshot(args.out, log)
            # The shared grid is dead here. Its private radial panels would
            # otherwise live through every moving-grid comparison. The
            # latter runs after both timed passes and never reads the cache.
            for table in static[0].tables:
                table.delete()
            # Generate only the inputs to the untimed comparison in wave
            # tiles. Retain all physical modes, directions and save times.
            replay = replace(config, wave_tiles=4, save_windows=())
            tiled = jax.jit(solve(k, 8, replay))
            log["tail_input"] = asdict(replay)
            full_maps = lens_map.build(ss) if args.limber_blocks else static[1][1]
            full = tail_work.build(ss, decode, solver.table, full_maps, device)
            tail_work.compare(
                args.out, log, x, recorded, lambda y: optical_inputs(y, tiled), full, target, secant
            )

        if dual and args.optical_work and args.precision == "single":
            from projection import adjoint_sky

            from .optical_work import compare

            log.setdefault("pipeline_end", time.time())
            project = adjoint_sky.build(ss, log["blocks"], schedule, native_low, force)
            fused = pipeline.projection(decode, project, args.width)

            @jax.jit
            def columns(history, times, bg, fixed, y):
                c, jac = sky(history, times, bg, fixed)
                parts, grad = target(y, c, jac)
                return c, parts, grad

            compare(
                args.out,
                log,
                x,
                recorded,
                optical_inputs,
                prior,
                dict(columns=columns, adjoint=fused),
            )
        if dual and args.dynamics and args.precision == "single":
            from .regime_cost import profile
            from .thermal import matched

            log.setdefault("pipeline_end", time.time())
            _, (late, _, _) = stages(solver.model, map_recombination=True, late_tau=True)
            (cpu_late, _), host_info = paired_background(late, x[0, :, :6], dual=True, split=True)
            log["thermal"] = dict(host=host_info, runs=[])

            def delayed(y):
                return matched(prepare, lambda row: cpu_late(row[:, :6]), y, log["thermal"]["runs"])

            profile(
                args.out,
                log,
                x,
                recorded,
                k,
                config,
                delayed,
                consume,
                check,
                prior,
                secant,
                dynamics=True,
            )
        if dual and args.source_tiles and args.precision == "single":
            from .source_profile import compare as compare_sources

            log.setdefault("pipeline_end", time.time())
            project = shared_sky.projector(ss, log["blocks"], schedule, native=native_low)
            compare_sources(
                args.out,
                log,
                x,
                recorded,
                config,
                pe,
                ss,
                lambda y: on_device(prepare(y)),
                static,
                args.width,
                sky,
                project,
                target,
                check,
                secant,
                args.source_tiles,
            )
        return config, static, sky, native_low

    if args.radial_reciprocals:
        # Construct neither a shared reference grid nor a full-width ODE
        # workspace. Only the moving sky is being profiled in this mode.
        from . import tail_work

        if args.precision != "double" or args.chain_kernel:
            raise ValueError("Use physical double-precision histories for the radial comparison")
        (host, unpack), log["host"] = paired_background(
            native, x[0, :, :6], dual=True, split=True, workers=args.host_workers
        )
        prep = pipeline.prepare_pairs(unpack, encode)
        tiled = replace(opts, wave_tiles=4, save_windows=())
        log["tail_input"] = asdict(tiled)
        integrate_history = jax.jit(solve(k, 8, tiled))

        def histories(y):
            physical, background = prep(jax.device_put(host(y[:, :6]), device))
            h, stats, _ = jax.block_until_ready(integrate_history(*physical))
            if not bool(jnp.all((stats[..., 0] == 0) & (stats[..., 3] == 500))):
                raise ArithmeticError("Incomplete FP64 histories in the radial comparison")
            return h, physical[-1], background, None, jax.device_put(y, device)

        full = tail_work.build(
            ss,
            decode,
            solver.table,
            lens_map.build(ss),
            device,
            reciprocals=True,
            layouts=args.radial_layouts,
            blocks=args.radial_blocks,
            include_angles=args.moving_angles,
        )
        from .radial_parts import probe

        tail_work.compare(
            args.out,
            log,
            x,
            recorded,
            histories,
            full,
            target,
            secant,
            profile=probe(ss, decode, tuple(k for k in full[0] if k not in tail_work.ANGULAR)),
        )
    else:
        state = exercise(False, None, None, None)
        exercise(True, *state)
    log["end"] = time.time()
    snapshot(args.out, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("positions", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--precision", choices=("double", "single"), required=True)
    p.add_argument("--radial-families", type=int, choices=(2, 3), default=3)
    p.add_argument(
        "--reduce-waves",
        action="store_true",
        help="Integrate the angular spectra inside each bounded wave tile",
    )
    p.add_argument(
        "--wave-precision",
        choices=("float64", "float32"),
        default="float64",
        help="Precision for the shared coarse wave products after FP64 geometric interpolation",
    )
    p.add_argument(
        "--limber-blocks",
        action="store_true",
        help="Use sparse spline panels and stream the two linear lensing moments",
    )
    p.add_argument(
        "--angular-response",
        action="store_true",
        help="Share the two deflection responses across forward spectral columns",
    )
    p.add_argument(
        "--limber-moments",
        action="store_true",
        help="Use the primordial amplitude and tilt moments in the linear lensing potential",
    )
    p.add_argument(
        "--bounded-sky",
        action="store_true",
        help="Stream wave panels and Limber evaluations within the shared projector",
    )
    p.add_argument(
        "--integrated-score",
        action="store_true",
        help="Use the optimized derivative path with a single device call per score",
    )
    p.add_argument(
        "--chain-kernel",
        action="store_true",
        help="Use the production thermal proposal and cross sparse ordering with anchored prefixes",
    )
    p.add_argument("--host-workers", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--width", type=int, choices=(2, 4, 8), default=4)
    p.add_argument("--groups", type=int, choices=(0, 1, 2, 4), default=2)
    p.add_argument("--batches", type=int, default=6)
    p.add_argument(
        "--regimes",
        action="store_true",
        help="Profile the reduced early system and the DISCO direction policy in single precision",
    )
    p.add_argument(
        "--optical-work",
        action="store_true",
        help="Compare six forward spectral columns with a scalar Planck pullback in single-precision mode",
    )
    p.add_argument(
        "--dynamics",
        action="store_true",
        help="Apply delayed optical-depth propagation and profile tangent elision and radiation time",
    )
    p.add_argument(
        "--moving-angles",
        action="store_true",
        help="Compare full angular maps on the ordered radial path",
    )
    variants = p.add_mutually_exclusive_group()
    variants.add_argument(
        "--radial-blocks", action="store_true", help="Profile split panels and mixed residuals"
    )
    variants.add_argument(
        "--radial-layouts", action="store_true", help="Add three moving FP64 coefficient layouts"
    )
    radial = p.add_mutually_exclusive_group()
    radial.add_argument(
        "--radial-reciprocals",
        action="store_true",
        help="Time full FP64 skies with packed, factored reciprocal and ordered radial evaluation",
    )
    radial.add_argument(
        "--paired-debye",
        action="store_true",
        help="Check full-angle FP64 projection with the paired Debye table",
    )
    p.add_argument(
        "--source-tiles",
        type=int,
        choices=(0, 1, 2, 4),
        default=0,
        help="Emit optical and matter fields before combining a fixed number of wave tiles",
    )
    args = p.parse_args()
    if args.moving_angles and not args.radial_blocks:
        p.error("--moving-angles requires --radial-blocks")
    if (args.radial_layouts or args.radial_blocks) and not args.radial_reciprocals:
        p.error("Coefficient layouts require --radial-reciprocals")
    if args.integrated_score and (
        not args.chain_kernel
        or args.regimes
        or args.optical_work
        or args.dynamics
        or args.paired_debye
        or args.radial_reciprocals
        or args.source_tiles
    ):
        p.error("The integrated score needs the chain kernel without unrelated probes")
    if args.reduce_waves and (not args.bounded_sky or args.optical_work):
        p.error("In-tile integration needs the bounded forward projection")
    run(args)
