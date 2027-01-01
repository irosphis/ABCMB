"""Build a mixed direct force and a separate physical value-only acceptance path."""

from dataclasses import asdict, replace

import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline
from .stream import angle_method, full_inputs, moving_projector, paired_background


def checked(history, stats, project, args, samples):
    """Propagate invalid physical trajectories. The driver refuses nonfinite blocks."""
    valid = jnp.all((stats[..., 0] == 0) & (stats[..., 3] == samples), axis=-1)
    c, jac = project(history, *args)
    valid &= jnp.all(jnp.isfinite(c), axis=(1, 2))
    if jac is not None:
        valid &= jnp.all(jnp.isfinite(jac), axis=(0, 2, 3))
        jac = jnp.where(valid[None, :, None, None], jac, jnp.nan)
    return jnp.where(valid[:, None, None], c, jnp.nan), jac


def moving(ss, decode, dual, *, factored=False, radial=None, angle=None, response=False):
    """Keep the moving native grid and all angular samples in each optical comparison."""
    call = moving_projector(
        ss, dual, radial=radial, factored=factored, angle=angle, response=response
    )

    def project(table, z, dz, dp, pt, dpt, angular, _):
        return call(table, z, dz, dp, pt, dpt, angular)

    return pipeline.projection(decode, project, 2)


def endpoint_sky(solver, decode, variant):
    """Choose one moving FP64 projection once, for every accepted or proposed state."""
    table, angular, projection = full_inputs(solver, variant)
    sky = moving(
        solver.model.SS,
        decode,
        False,
        factored=variant != "native",
        radial=projection.radial,
        angle=angle_method(variant),
    )
    return sky, (table, angular, ()), projection


def grouped_score(optics, score, *, tau_only=False):
    """Reduce the physical columns to one force within a chain group."""
    from score import pullback

    def project(h, times, background, arrays, rows):
        c, jac = optics(h, times, background, arrays)
        directions = 3 if tau_only else 6
        if jac.shape != (directions, *c.shape) or c.shape[0] != len(rows):
            raise ValueError(f"Expected {directions} independent spectral columns per physical row")
        parts, gx, gc = score(rows, c)
        if tau_only:
            # Only tau, ln(10^10 As) and ns have spectral tangents. The
            # first three whitened momenta will rotate without a kick.
            grad = gx.at[:, 3:6].add(jnp.einsum("dijk,ijk->id", jac, gc))
            return c, parts, grad
        return c, parts, pullback(gx, gc, jac)

    return project


def build(
    solver,
    example,
    args,
    log,
    *,
    projection_force=None,
    group_force=None,
    double_compiler=None,
    compare_values=None,
    ahead=None,
):
    """One scan uses a modax FP32 force and an independent FP64 endpoint.

    The endpoint uses the warp implementation or separately compiled
    modax code. All CPU, likelihood and HMC work remains in FP64.
    """
    from boltzmann import stages
    from projection import lens_map, long_waves, shared_sky
    from projection.angular import geometry
    from projection.local import initial_values
    from projection.options import Projection
    from research.planck.hmc.operator.device.binding import make_call
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces

    from .endpoint_plan import FIVE_FIELD
    from .evolution import solve
    from .chain_groups import evaluate
    from .live import settings

    if solver.projection != Projection() or solver.evolution.pcr_precision != "fp64":
        raise ValueError("Require the native projection and FP64 base integrator options")
    if log["kernel"].get("coupling") == "early_channels" and (
        args.force_time != "log" or args.sensitivity_budget
    ):
        raise ValueError(
            "The compact response requires one direction per thread in log scale factor"
        )
    scope = log["kernel"].get("ceiling_scope")
    if scope in ("probe", "followers") or (scope == "hierarchy") != args.adaptive_followers:
        raise ValueError("The physical trajectory and the loaded follower policy disagree")
    if projection_force is not None and args.projection != "shared":
        raise ValueError("The optical adjoint requires the shared projection")
    projected = None
    pe, ss = solver.model.PE, solver.model.SS
    # Select endpoint chemistry independently of the response used for kicks.
    offline = getattr(args, "pilot_bank", None) is not None
    if offline and not (args.saha_panels and args.pilot_kicks and args.modax_endpoint):
        raise ValueError(
            "A stored response requires the separate thermal path for physical acceptance"
        )
    native = None
    if not offline:
        model = solver.model
        if args.saha_panels:
            from .saha import activate

            model = activate(model)
        _, (native, _, _) = stages(
            model, map_recombination=True, late_tau=args.late_tau, integral_order=args.force_cells
        )
    mode = getattr(args, "phase_precision", None)
    if mode and not (offline and getattr(solver, "external_ode", False)):
        raise ValueError("Phase trials require the external value reader and a stored pilot")
    batched_thermal = getattr(args, "thermal_batches", False)
    thermal_rodas = getattr(args, "thermal_rodas", False)
    if thermal_rodas and not (
        batched_thermal and getattr(args, "evolution_profile", None) == "combined164"
    ):
        raise ValueError("Use Rodas5P chemistry only in a batched combined164 endpoint")
    if batched_thermal and not getattr(solver, "external_ode", False):
        raise ValueError("Batched thermal output requires the external endpoint")
    if getattr(solver, "external_ode", False):
        if not offline or (double_compiler is None and mode != "sss"):
            raise ValueError(
                "The external reader requires a stored pilot and a compatible modax endpoint"
            )
        opacity = getattr(args, "panel_opacity", False)
        thermal_lu = getattr(args, "thermal_lu", False)
        if batched_thermal:
            if not (opacity and thermal_lu and args.common_grid):
                raise ValueError("Batched thermal output needs the opacity and LU shared endpoint")
        elif opacity or thermal_lu:
            from .thermal_values import endpoint_settings, producer

            with jax.default_device(jax.devices("cpu")[0]):
                endpoint_background = producer(
                    solver.model, "opacity" if opacity else "native", thermal_lu=thermal_lu
                )
            log["endpoint_thermal"] = endpoint_settings(opacity=opacity, thermal_lu=thermal_lu)
        else:
            endpoint_background = solver.host_values
    else:
        endpoint_background = (
            stages(solver.model, map_recombination=True)[1][0] if args.saha_panels else native
        )
    log["saha_panels"] = args.saha_panels
    encode, decode = interfaces(pe, Grid())
    k = np.asarray(pe.k_axis_perturbations)
    five = getattr(args, "evolution_profile", None) in FIVE_FIELD
    if five:
        from . import source_tiles

        if not (offline and mode == "sss" and args.common_grid and compare_values is None):
            raise ValueError("Use the five-field observer in a frozen, banded SSS solve")
        decode = source_tiles.decoder(jnp.asarray(k))
    groups = args.chain_groups
    if groups < 1 or len(example) % (2 * groups) or bool(ahead) != args.prefetch:
        raise ValueError("Unexpected chain group layout")
    value_groups = groups // 2 if args.join_values else groups
    starting_rows = example
    value_example = example[: len(example) // value_groups]
    example = example[: len(example) // groups]
    log.update(
        chain_groups=groups,
        group_size=len(example),
        prefetch=ahead is not None,
        value_groups=value_groups,
        value_group_size=len(value_example),
    )
    if ahead is not None:
        log["host_counters"] = ahead.counters
    bounded = getattr(args, "bounded_build", False)
    if batched_thermal:
        from .thermal_values import endpoint_settings
        from .thermal_workers import parallel_background

        value_host, log["value_host"] = parallel_background(
            solver.model,
            value_example,
            split=False,
            workers=args.host_workers,
            ahead=ahead,
            bounded=bounded,
            thermal_rodas=thermal_rodas,
        )
        log["endpoint_thermal"] = endpoint_settings(
            opacity=True,
            thermal_lu=True,
            batch_width=len(value_example) // args.host_workers,
            thermal_rodas=thermal_rodas,
        )
    else:
        if bounded:
            from .bounded_build import retain_pair

            endpoint_background = retain_pair(endpoint_background, value_example, False)
        value_host, log["value_host"] = paired_background(
            endpoint_background, value_example, dual=False, workers=args.host_workers, ahead=ahead
        )
    tau_only = args.tau_kick
    pilot_host = None
    force_native = native
    if tau_only:
        from functools import partial

        if (
            group_force is None
            or not args.late_tau
            or args.emit_sources
            or args.quiet_tau
            or log["kernel"].get("ceiling_scope") in ("source_window", "hierarchy")
        ):
            raise ValueError("Require a local contraction and a single unanchored tau trajectory")
        # The metric always sees the full physical Jacobian. Its one-off
        # callback must not register as the queue's producer for the scan.
        pilot_host, log["pilot_host"] = paired_background(
            native, example, workers=args.host_workers
        )
        force_native = partial(native, tau_only=True)
    if bounded and not offline:
        from .bounded_build import retain_pair

        force_native = retain_pair(native, example, True, tau_only=tau_only)
    if not offline:
        force_host, log["force_host"] = paired_background(
            force_native, example, workers=args.host_workers, ahead=ahead
        )
    prep = pipeline.prepare_pairs(lambda tree: tree, encode)

    # A single launch across the modes and cosmologies in one group.
    narrow = None
    if double_compiler is None and mode != "sss":
        accept = make_call(pe, Grid(), 0, warp=True, evolution=solver.evolution)
        target_options = solver.evolution.options()
    else:
        from .evolution import Options

        one_mode = offline and len(value_example) == 32
        measure_width = one_mode and (
            args.pipeline_rounds == "measure" or getattr(args, "measure_width", False)
        )
        compare_width = (args.join_values and compare_values is not None) or measure_width
        launch = None
        if double_compiler is not None:
            launch, log["double_build"] = double_compiler(
                len(value_example) * len(k), comparison=compare_width
            )
        target_opts = Options(compact=True, early_system=True, drop_frozen=True, scan_phases=True)
        target_options = asdict(target_opts)
        if mode:
            from .phase_precision import PhasePrecision

            launch = PhasePrecision(launch, mode)
            target_options.update(lu="per-regime", precision_by_system=launch.record())
        control = "nominal"
        if getattr(args, "evolution_profile", None):
            from .mode_budget import physical_record

            if (
                not offline
                or mode != "sss"
                or not (len(value_example) == 16 or (one_mode and five))
            ):
                raise ValueError(
                    "Use 16-row SSS or 32-row five-field endpoints with a verified bank"
                )
            setting = physical_record(args.evolution_profile, solver.model)
            target_options["evolution_profile"] = setting
            control = setting["controller"]
        direct = solve(k, len(value_example), target_opts, value_ffi=launch, controller=control)
        if five:
            from .growth_replay import engine

            direct = engine(solver.model, direct)

        if compare_width:
            narrow = solve(k, len(example), target_opts, value_ffi=launch, controller=control)
            if five:
                narrow = engine(solver.model, narrow)

        if one_mode:
            from .endpoint_plan import EndpointPlan

            plan = EndpointPlan.from_groups(len(starting_rows), groups)
            if five:
                from .warp_cost import observer_images

                images = log["observer_images"] = observer_images(
                    target_opts, len(value_example) * len(k), guarded=control == "guarded"
                )
            else:
                images = log["double_build"]["images"]
            log["warp_layout"] = plan.launch(len(k), images, five=five)
            if measure_width:
                from .warp_cost import compare

                log["warp_comparison"] = compare(
                    starting_rows,
                    jax.jit(lambda rows: prep(value_host(rows))),
                    direct,
                    narrow,
                    solver.samples,
                    five=five,
                )
                print("Paired perturbation width replay complete", flush=True)

        def accept(table, start, cut, initial, saves, waves, *context):
            h, status, _ = direct(table, start, cut, initial, saves, *context)
            if five and h.shape != (1, len(value_example), 164, 500, 5):
                raise ValueError("The compact SSS observer must emit exactly five physical fields")
            return h, status

    from .endpoint_plan import projection_pair

    common = getattr(args, "common_grid", False)
    fallback, shared = projection_pair(args.endpoint_sky, common)
    full, target_arrays, target_projection = endpoint_sky(solver, decode, fallback)
    if getattr(args, "primary_spline", None):
        from .primary_spline import install

        target_arrays = install(args, log, ss, target_arrays)
    if common:
        from . import common_value

        if not offline or compare_values is not None:
            raise ValueError("Select a separate common-grid response run with a verified bank")
        full, target_arrays, log["common_grid"] = common_value.build(
            solver,
            decode,
            value_host,
            prep,
            len(value_example),
            full,
            target_arrays,
            shared,
            single_tables=args.single_tables,
            fp32_source_products=getattr(args, "fp32_source_products", False),
            project_time=getattr(args, "time_panels", False),
            residual_fraction=getattr(args, "lens_residual", None),
            profile=getattr(args, "projection_profile", None),
        )
        if target_options.get("evolution_profile"):
            log["common_grid"]["evolution_profile"] = target_options["evolution_profile"]
        if log.get("endpoint_thermal"):
            log["common_grid"]["endpoint_thermal"] = log["endpoint_thermal"]
        log["common_grid"]["primary_spline"] = getattr(args, "primary_spline", None) or "cubic"
    if compare_values is not None:
        compare_values(
            args,
            log,
            solver,
            decode,
            jax.jit(lambda y: prep(value_host(y))),
            accept,
            full,
            target_arrays,
            narrow=narrow,
        )

    def value(y, arrays, *, queue=()):
        def one(rows, prepared):
            physical, background = prep(prepared)
            observer = (background[0],) if five else ()
            h, stats = accept(*physical, pe.k_axis_perturbations, *observer)
            context = (physical[-1], background, arrays)
            if common:
                c, ratio = full(h, *context)
                valid = jnp.all((stats[..., 0] == 0) & (stats[..., 3] == solver.samples), axis=-1)
                return jnp.where(valid[:, None, None], c, jnp.nan), ratio
            return checked(h, stats, full, context, solver.samples)[0]

        if queue:
            return one(y, value_host(y[:, :6], *queue))
        return evaluate(y, value_host, one, value_groups, prefetch=args.prefetch)

    if offline:
        # No production tangent solver is needed when the derivative file is fixed.
        log.update(
            host_workers=args.host_workers,
            optics="frozen pilot",
            target_options=target_options,
            endpoint_sky=args.endpoint_sky,
            projection=target_projection.options(),
            force_cell_order=args.force_cells,
        )
        return None, value, (None, jax.block_until_ready(target_arrays))

    opts = replace(
        settings("reduced", precision="single"),
        stage_loop=log["kernel"].get("stages") == "rolled",
        window_control=log["kernel"].get("ceiling_scope") in ("source_window", "hierarchy"),
        fused=log["kernel"].get("stages") != "rolled",
        scan_phases=True,
        max_directions_per_thread=None if args.sensitivity_budget else 1,
        early_system=args.early_system or log["kernel"].get("coupling") == "early_channels",
        time_axis=args.force_time,
        merge_saves=args.merge_saves,
        quiet_prefix=(120, 120, 55, 0) if args.quiet_tau else (),
        passive_tau=bool(args.passive_tau),
        sensitivity_budget=args.sensitivity_budget,
        split_quotients=True,
        wave_tiles=args.wave_tiles,
    )
    mixed = Projection("float32", 0.125, "float32", "full")
    angle = geometry(ss, fraction=mixed.fraction, precision=mixed.angular)
    if args.projection == "shared" or args.groups:
        physical, background = jax.jit(lambda y: prep(value_host(y)))(value_example)
        if args.groups:
            caps = pipeline.host_plan(physical, k, args.groups, opts.rate)
            opts = replace(opts, save_windows=caps)
    if args.compare_saves or args.passive_tau == "measure":
        from .save_cost import compare
        from .measure import snapshot

        label = "save_comparison" if args.compare_saves else "passive_comparison"
        log[label] = compare(
            starting_rows,
            groups,
            jax.jit(lambda y: prep(force_host(y))[0]),
            k,
            opts,
            passive=bool(args.passive_tau),
        )
        snapshot(args.out, log)
        print(label, "paired ratios", log[label]["paired_speedup"], flush=True)

    if args.emit_sources:
        from . import source_tiles

        if args.projection not in ("linear", "shared"):
            raise ValueError("Select a projection that reads the four coarse fields")
        integrate, decode = source_tiles.build(pe, ss, len(example), opts)
    else:
        integrate = solve(k, len(example), opts)
    if args.projection == "shared":
        chi, measure = pipeline.geometry(ss, background[0], physical[-1])
        schedule = shared_sky.Schedule(
            radials=args.radial_families,
            bounded=args.bounded_sky,
            limber_moments=args.limber_moments or args.limber_blocks,
            angular_response=args.angular_response,
            wave_precision=args.wave_precision,
            reduce_waves=args.reduce_waves,
        )
        tiles, cache = shared_sky.build(ss, chi[0], measure[0], schedule)
        small, low = long_waves.make(ss, cache.chi, schedule, tau_only=tau_only)
        ref_arrays = cache, (angle, lens_map.build(ss, compact=args.limber_blocks)), small
        sweep = None
        if args.sweep_limber:
            from projection import limber_sweep

            sweep = limber_sweep.make_call(5)
        fixed = shared_sky.projector(ss, tiles, schedule, native=low, sweep=sweep)
        optics = pipeline.projection(decode, fixed, args.width)
        if projection_force is not None:
            from projection import adjoint_sky

            one_bar = adjoint_sky.build(ss, tiles, schedule, low, projection_force)
            projected = pipeline.projection(decode, one_bar, args.width)
        log.update(
            schedule=asdict(schedule),
            blocks_radial=tiles,
            radial_width=args.width,
            limber_blocks=args.limber_blocks,
            sweep_limber=args.sweep_limber,
        )
    else:
        linear = args.projection == "linear"
        optics = moving(ss, decode, True, factored=linear, radial=mixed.radial)
        samples = jax.device_put(initial_values(solver.table[0], mixed.radial), solver.gpu)
        ref_arrays = (
            (*solver.table, samples),
            (angle, lens_map.build(ss)) if linear else angle,
            (),
        )

    if group_force is not None:
        if projected is not None:
            raise ValueError("Choose either grouped columns or the optical adjoint")
        projected = grouped_score(optics, group_force, tau_only=tau_only)

    def joint(y, arrays, *, contract=False, queue=()):
        # The pilot needs spectral columns for the metric. The orbit only
        # needs their contraction with one score cotangent per cosmology.
        if (contract and (projected is None or y.shape[-1] != 27)) or (
            not contract and y.shape[-1] != 6
        ):
            raise ValueError("Supply six physical inputs for a pilot or 27 for a projected force")
        pilot = tau_only and not contract
        if queue:
            if pilot:
                raise ValueError("The single-tangent orbit must contract within the group")
            return joint_group(y, force_host(y[:, :6], *queue), arrays, contract)
        return evaluate(
            y,
            pilot_host if pilot else force_host,
            lambda rows, data: joint_group(rows, data, arrays, contract),
            groups,
            prefetch=args.prefetch and not pilot,
            columns=not contract,
        )

    def joint_group(y, data, arrays, contract):
        physical, background = prep(data)
        context = background[:2] if args.emit_sources else ()
        h, stats, _ = integrate(*physical, *context)
        if contract:
            c, terms, grad = projected(h, physical[-1], background, arrays, y)
            valid = jnp.all((stats[..., 0] == 0) & (stats[..., 3] == solver.samples), axis=-1)
            for item in (c, terms, grad):
                valid &= jnp.all(jnp.isfinite(item).reshape(len(y), -1), axis=1)
            return (
                jnp.where(valid[:, None, None], c, jnp.nan),
                jnp.where(valid[:, None], terms, jnp.nan),
                jnp.where(valid[:, None], grad, jnp.nan),
            )
        return checked(h, stats, optics, (physical[-1], background, arrays), solver.samples)

    log.update(
        force_options=asdict(opts),
        adjoint_sky=projection_force is not None,
        group_pullback=group_force is not None,
        delayed_tau=args.late_tau,
        pilot_ode_directions=4,
        kick_ode_directions=1 if tau_only else 4,
        force_cell_order=args.force_cells,
        host_workers=args.host_workers,
        force_projection=mixed.options(),
        force_output_fields=5 if args.emit_sources else 25,
        optics=args.projection,
        target_options=target_options,
        endpoint_sky=args.endpoint_sky,
        projection=target_projection.options(),
    )
    return joint, value, jax.block_until_ready((ref_arrays, target_arrays))
