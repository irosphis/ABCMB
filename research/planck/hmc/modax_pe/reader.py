"""A tabulated upstream block for the pinned modax 0.9.0 reader.

The public graph computes its upstream from an ODE. ABCMB has already
solved recombination with HyRex, and each perturbation has its own start
and switch times. Reuse the same reader and joint Enzyme integration as
modax._blocks._sequential. Keep the private, version-specific calls here.
"""

import os
from functools import lru_cache
from importlib.metadata import version

import jax.numpy as jnp
import modax
import numpy as np

from .events import READ
from .frozen import layout, system_key, thread_limit
from .hierarchy import KEEP, PATTERN, N, build, rhs
from .selected_saves import selector

if version("modax-solvers") != "0.9.0":
    raise ImportError("The tabulated reader requires modax-solvers==0.9.0")
from modax._solve import (
    KernelOptions,
    SensitivitySpec,
    SolveSettings,
    _run,
    _system,
    normalize_sparsity,
)

read = selector("read", READ)
keep = selector("pick_primal", KEEP)


@lru_cache(None)
def _specialization(
    directions,
    stage_loop,
    fused,
    lu,
    compact,
    phase=None,
    split_quotients=False,
    time_axis="log",
    normalize_growth=False,
    colour_control=False,
    nested_control=False,
    full_saves_control=False,
    repeat_control=False,
    window_control=False,
    directed_control=False,
    storage_control=False,
    physical_sources=False,
    shared_steps=False,
    lane_output=False,
    reuse_padding=False,
):
    columns, hook = (READ, read) if directions else (KEEP, keep)
    method = modax.Rodas5P(
        gains=modax.PIDGains(0.30, 0.96),
        stage_loop=stage_loop,
        fuse_stages=fused and not directions,
        lu_precision=lu,
    )
    callback, n, sparse = rhs, N, PATTERN
    width = 9 if compact else 3
    if phase is not None:
        sub = layout(phase, compact, split_quotients)
        n, sparse, callback = len(sub.active), sub.pattern, sub.rhs
        width += len(sub.frozen)
        columns = tuple(sub.active.index(i) for i in columns if i in sub.active)
        fn = f"keep_{phase}_{int(bool(directions))}"
        hook = selector(fn, columns)
    elif compact:
        from .compact import reduced_rhs

        callback = reduced_rhs(split_quotients)
    elif split_quotients:
        callback, sparse = build(True)
    if normalize_growth:
        from .growth import condition

        if phase != "early" or columns[0] != 0:
            raise ValueError("Growth normalization needs metric-first pre-fluid data")
        callback = condition(callback)
        sparse = sparse.copy()
        np.fill_diagonal(sparse, True)
    if time_axis != "log":
        from .radiation_time import reparameterize

        degree = (37 if modax.precision == "single" else 49) if modax.target == "cuda" else None
        callback = reparameterize(
            callback, degree=degree if time_axis == "radiation" else None, axis=time_axis
        )
    if colour_control:
        from .affine import colour_callback

        callback = colour_callback(callback)
    if nested_control and phase == "early":
        from .coupling import nested_callback

        callback = nested_callback(callback)
    if repeat_control and phase == "early":
        from .coupling import repeated_control

        callback = repeated_control(callback)
    if shared_steps:
        from modax import _generated

        if not (
            getattr(_generated, "ABCMB_SHARED_STEPS", False)
            and window_control
            and phase == "early"
            and directions == 1
            and compact
            and split_quotients
            and time_axis == "log"
            and lu == "fp32"
            and not physical_sources
            and modax.precision == "single"
        ):
            raise ValueError("Use the marked four-copy early FP32 response solver")
    if lane_output:
        from modax import _generated
        from .lane_saves import LANES

        if not (
            getattr(_generated, "ABCMB_LANE_SAVES", 0) == LANES
            and window_control
            and compact
            and directions == 1
            and phase is not None
            and split_quotients
            and time_axis == "log"
            and not physical_sources
            and modax.precision == "single"
        ):
            raise ValueError("Require the lane-output FP32 sensitivity overlay")
    if window_control or directed_control or storage_control:
        if full_saves_control:
            raise ValueError("Use tagged controls with selected saves")
        prefix = ("window_" if window_control else "") + ("directed_" if directed_control else "")
        prefix += "slots_" if storage_control else ""
        if shared_steps:
            prefix += "shared_"
        if lane_output:
            prefix += "lane_"
        hook = selector(prefix + hook.__name__, columns)
        if lane_output:
            hook._abcmb_lanes = True
        if shared_steps:
            hook._abcmb_shared = True
        hook._abcmb_window = window_control
        hook._abcmb_early = phase in ("early", "horizon")
        hook._abcmb_directed = directed_control
        if storage_control:
            hook._abcmb_storage = True
    if full_saves_control:
        hook = selector(f"full_{hook.__name__}", columns)
        del hook._abcmb_selection
    if physical_sources:
        from modax import _generated

        from .source_store import slots

        if not getattr(_generated, "ABCMB_PHYSICAL_SOURCES", False):
            raise ValueError("Load the isolated modax_pe.source_store overlay first")
        if (
            phase is None
            or not compact
            or directions
            or time_axis != "log"
            or normalize_growth
            or full_saves_control
            or not (
                modax.precision == "double"
                or (modax.precision == "single" and split_quotients and lu == "fp32")
            )
        ):
            raise ValueError("Use a reduced FP64 or stable FP32 value system")
        hook._abcmb_sources = slots(sub.active, sub.frozen)
    if reuse_padding:
        from modax import _generated

        if not (
            getattr(_generated, "ABCMB_REUSE_PADDING", False)
            and phase is not None
            and directions == 1
            and compact
            and split_quotients
            and lu == "fp32"
            and time_axis == "log"
            and modax.precision == "single"
            and not (physical_sources or lane_output or full_saves_control or shared_steps)
        ):
            raise ValueError("Load the isolated selected-save response overlay")
        hook._abcmb_reuse_padding = True
    block = modax.Block(
        callback,
        method=method,
        sparsity=sparse,
        save_hook=hook,
        save_history=False,
        save_states=columns,
    )
    pattern = normalize_sparsity(block.sparsity, n)
    system = _system(
        block.rhs,
        n,
        pattern,
        block.save_hook,
        5 if physical_sources else len(columns),
        upstreams=(8 if compact else 60,),
        save_states=tuple(block.save_states),
    )
    # Match the primal-only error controller of the ABCMB CUDA path.
    spec = SensitivitySpec(n, width, directions, False) if directions else None
    options = KernelOptions(
        method=block.method,
        spec=spec,
        save_history=block.save_history,
        cache=os.environ.get("ABCMB_MODAX_CACHE") == "1",
    )
    return system, options


def launch_plan(
    config,
    directions,
    phase,
    *,
    physical_sources=False,
    shared_steps=False,
    lane_output=False,
    reuse_padding=False,
):
    """One definition of the CUDA interval variant for profiling and ahead-of-time compilation."""
    from .groups import sizes

    tag = system_key(phase, early=config.early_system, late=config.drop_frozen)
    limit = thread_limit(
        tag, config.compact, config.max_directions_per_thread, config.sensitivity_budget
    )
    copies, width = sizes(directions, limit)
    system, options = _specialization(
        width,
        config.stage_loop,
        config.fused,
        config.lu,
        config.compact,
        tag,
        config.split_quotients,
        config.time_axis,
        config.normalize_growth and tag == "early",
        config.colour_control,
        config.nested_control,
        config.full_saves_control,
        config.repeat_control,
        config.window_control,
        config.directed_control,
        config.storage_control and tag in ("early", "horizon"),
        physical_sources,
        shared_steps and tag == "early",
        lane_output,
        reuse_padding,
    )
    params = 9 if config.compact else 3
    if tag is not None:
        sub = layout(tag, config.compact)
        if physical_sources:
            from .source_store import frozen_inputs

            params += len(frozen_inputs(sub.active, sub.frozen))
        else:
            params += len(sub.frozen)
    return system, options, copies, width, params * (width + 1)


def gpu_resources(config, directions, count, phase=None, *, physical_sources=False):
    """Read the current CUDA launch's geometry, stack, registers and residency limit."""
    import ctypes

    from modax._jax_numba_custom_call import _driver_int, local_bytes, resident_blocks
    from modax._solve import _make_jax_launch, make_generated_kernel

    if modax.target != "cuda":
        raise RuntimeError("Resource queries require a live GPU")
    system, options, copies, width, params = launch_plan(
        config, directions, phase, physical_sources=physical_sources
    )
    launch = _make_jax_launch(system, copies * count, params, options, True)
    dispatch, _ = make_generated_kernel(system, params, options)
    driver = ctypes.CDLL("libcuda.so.1")
    func = ctypes.c_void_p(launch.function)
    threads = int(np.prod(launch.block))
    device = _driver_int(driver.cuCtxGetDevice)
    return {
        "cache_hits": int(sum(dispatch.stats.cache_hits.values())) if options.cache else 0,
        "cache_misses": int(sum(dispatch.stats.cache_misses.values())) if options.cache else 0,
        "copies_per_mode": copies,
        "directions_per_thread": width,
        "grid": launch.grid,
        "block": launch.block,
        "dynamic_shared_bytes": launch.shared_mem,
        "multiprocessors": _driver_int(driver.cuDeviceGetAttribute, 16, device),
        "threads_per_sm": _driver_int(driver.cuDeviceGetAttribute, 39, device),
        "local_bytes_per_thread": local_bytes(launch.function),
        "registers_per_thread": _driver_int(driver.cuFuncGetAttribute, 4, func),
        "resident_blocks_per_sm": resident_blocks(launch.function, threads, launch.shared_mem),
    }


def scales(waves, batch, split=0.01, limber=0.50232097996148495):
    """Apply the three ABCMB tolerances in one modax launch.

    For a homogeneous linear RHS a constant rescaling z=c y preserves
    z'=A z. With w=r/r_k and c=a r_k/(r a_k), the error component
    w c e/(a+r c |y|) is e/(a_k+r_k |y|) even at y=0.
    """
    k = np.asarray(waves)
    r = np.where(k > limber, 1.0e-3, np.where(k > split, 1.0e-4, 1.0e-5))
    a = np.where(k > limber, 1.0e-5, np.where(k > split, 1.0e-6, 1.0e-10))
    weights = np.repeat(1.0e-4 / r, batch)
    return 1.0e-2 * r / a, np.repeat(weights[:, None], N, axis=1)


def restore_fields(saved, initial, phase, compact):
    """Fill frozen fields after merging sensitivity groups and removing padding.

    The active columns are in KEEP or READ order. Select a valid source
    column even for a frozen entry, then take that entry from the initial
    state. Broadcasting the entry values avoids a scatter into a separate
    copy of the full history for every replicated trajectory.
    """
    kept = READ if initial.shape[0] > 1 else KEEP
    active = np.isin(kept, layout(phase, compact).active)
    if not active.any() or saved.shape[-1] != active.sum() or saved.shape[:3] != initial.shape[:3]:
        raise ValueError("Inconsistent reduced history")
    slots = np.maximum(np.cumsum(active) - 1, 0)
    return jnp.where(active, saved[..., slots], initial[..., np.asarray(kept)][..., None, :])


def segment(
    tab,
    initial,
    times,
    p,
    weights,
    *,
    stage_loop,
    fused,
    lu,
    tighten,
    max_steps,
    constants=None,
    phase=None,
    quiet=0,
    audit_skips=False,
    time_axis="log",
    normalize_growth=False,
    colour_control=False,
    nested_control=False,
    full_saves_control=False,
    repeat_control=False,
    window_control=False,
    directed_control=False,
    storage_control=False,
    split_quotients=False,
    separate_tau=False,
    value_ffi=None,
    source_weights=None,
    prefix_only=False,
    shared_steps=False,
    lane_output=False,
    reuse_padding=False,
):
    """Return a full endpoint and only the evolving saved fields when reduced."""
    columns, batch, waves, states = initial.shape
    compact = constants is not None
    if states != N or tab.shape[2:] != (columns, 17 if compact else 121):
        raise ValueError("Invalid joint modax input layout")
    if times.shape[:2] != (batch, waves) or p.shape != (batch, waves, 3):
        raise ValueError("Inconsistent mode layout")
    if prefix_only and (columns != 1 or window_control or not compact or value_ffi is not None):
        raise ValueError("The adaptive prefix requires a compact single-precision value solve")
    if not 0.0 < tighten <= 1.0:
        raise ValueError("Use a positive tolerance multiplier at most one")
    system, options = _specialization(
        columns - 1,
        stage_loop,
        fused,
        lu,
        compact,
        phase,
        split_quotients,
        time_axis,
        normalize_growth,
        colour_control,
        nested_control,
        full_saves_control,
        repeat_control,
        window_control or prefix_only,
        directed_control,
        storage_control,
        source_weights is not None,
        shared_steps,
        lane_output,
        reuse_padding,
    )
    if phase is not None:
        sub = layout(phase, compact)
        full = initial
        states = len(sub.active)
        initial = full[..., np.asarray(sub.active)]
        # Keep the same RMS error including the exact zeros of omitted rows.
        weights = weights[:, sub.active] * np.sqrt(states / N)
    if normalize_growth:
        from .growth import basis, scale

        factor = scale(times, p[..., :1])
        initial = basis(initial, factor[..., 0])
    count = batch * waves
    table = tab.reshape(batch, tab.shape[1], -1)
    if source_weights is not None:
        if (
            value_ffi is not None
            or quiet
            or source_weights.dtype != jnp.float64
            or source_weights.shape != (batch, times.shape[-1] - 2, 34)
        ):
            raise ValueError("Expected two FP64 coefficient rows per physical sample")
        # The forward-only Hermite cursor stops at the final integration
        # knot. Store the observer behind it, sharing the same row per k.
        table = jnp.concatenate((table, source_weights.reshape(batch, -1, 17)), axis=1)
    rows = jnp.tile(jnp.arange(batch, dtype=jnp.int32), waves)
    joint = initial.transpose(2, 1, 0, 3).reshape(count, -1)
    params = jnp.pad(p.transpose(1, 0, 2).reshape(count, 3), ((0, 0), (0, 3 * (columns - 1))))
    if compact:
        other = jnp.broadcast_to(constants.transpose(1, 0, 2), (waves, batch, columns, 6))
        params = jnp.concatenate(
            (params.reshape(count, columns, 3), other.reshape(count, columns, 6)), -1
        ).reshape(count, -1)
    if phase is not None:
        indices = sub.frozen
        if source_weights is not None:
            from .source_store import frozen_inputs

            indices = frozen_inputs(sub.active, sub.frozen)
        frozen = full[..., np.asarray(indices)].transpose(2, 1, 0, 3).reshape(count, columns, -1)
        params = jnp.concatenate([params.reshape(count, columns, -1), frozen], axis=-1).reshape(
            count, -1
        )
    t = times.transpose(1, 0, 2).reshape(count, -1)
    if time_axis != "log":
        from .radiation_time import coordinate

        t = coordinate(t, time_axis)
    if window_control:
        if columns != 2 or batch % 4 or quiet:
            raise ValueError("Expected one anchor and three independent tangent copies")
        # A full warp should not wait for the long trajectory of every
        # fourth lane. Place the accurate cohort before all fast copies.
        from .passive import order as cohort_order

        order = cohort_order(count, separate_tau)
        reverse = np.argsort(order).astype(np.int32)
        joint, t, params, rows = (a[order] for a in (joint, t, params, rows))
        weights = weights[order]
    settings = SolveSettings(1.0e-4 * tighten, 1.0e-6 * tighten, 0.01, max_steps, weights)
    if value_ffi is not None:
        if (
            columns != 1
            or not compact
            or phase is None
            or lu != "fp64"
            or split_quotients
            or quiet
            or time_axis != "log"
            or normalize_growth
            or window_control
            or directed_control
            or storage_control
            or stage_loop
            or not fused
        ):
            raise ValueError("External FP64 launches are limited to native compact value systems")
        last, q, stats = value_ffi(phase, joint, t, params, table, rows, settings)
    elif quiet:
        from .quiet import evaluate

        def launch(y, times, p, ids, control):
            return _run(
                system,
                y,
                times,
                p,
                table,
                ids,
                options=options,
                settings=control,
                return_stats=True,
            )

        last, q, stats = evaluate(launch, joint, t, params, tab, rows, settings, quiet)
    else:
        last, q, stats = _run(
            system,
            joint,
            t,
            params,
            table,
            rows,
            options=options,
            settings=settings,
            return_stats=True,
        )
    if lane_output:
        from .lane_saves import restore

        q = restore(q)
    if window_control:
        last, q = last[reverse], q[reverse]
        stats = {k: stats[k][reverse] for k in ("accepted_steps", "rejected_steps", "loop_steps")}
    end = last.reshape(waves, batch, columns, states).transpose(2, 1, 0, 3)
    saved = q.reshape(waves, batch, times.shape[-1], columns, -1).transpose(3, 1, 0, 2, 4)
    if normalize_growth:
        end = basis(end, factor[..., -1], undo=True)
        saved = basis(saved, factor, undo=True)
    if phase is not None:
        end = full.at[..., np.asarray(sub.active)].set(end)
    counts = jnp.stack(
        [
            stats[x].reshape(waves, batch).T
            for x in ("accepted_steps", "rejected_steps", "loop_steps")
        ],
        -1,
    )
    if audit_skips:
        from .quiet import audit

        counts = audit(counts, stats.get("elided", False), quiet)
    return end, saved, counts
