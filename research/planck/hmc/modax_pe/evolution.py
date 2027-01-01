"""ABCMB scalar evolution with shared HyRex tables and modax Rodas5P."""

import itertools
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import events, merged_saves, phase_precision
from .frozen import system_key, thread_limit
from .groups import grouped, sizes
from .hierarchy import KEEP
from .reader import restore_fields, scales, segment


@dataclass(frozen=True)
class Options:
    rate: int = 512
    aligned: bool = True
    compact: bool = False
    drop_frozen: bool = False
    scan_phases: bool = False
    split_quotients: bool = False
    max_directions_per_thread: int | None = None
    stage_loop: bool = False
    fused: bool = True
    lu: str = "fp64"
    tighten: float = 1.0
    max_steps: int = 2048
    # Negative controls for the event derivative tests.
    move_boundaries: bool = True
    move_saves: bool = True
    wave_tiles: int = 1
    save_windows: tuple[tuple[int, ...], ...] = ()
    early_system: bool = False
    sensitivity_budget: int = 0
    quiet_prefix: tuple[int, ...] = ()
    time_axis: str = "log"
    normalize_growth: bool = False
    colour_control: bool = False
    nested_control: bool = False
    full_saves_control: bool = False
    repeat_control: bool = False
    window_control: bool = False
    directed_control: bool = False
    storage_control: bool = False
    merge_saves: bool = False
    passive_tau: bool = False
    horizon: str | None = None

    def __post_init__(self):
        sizes(0, self.max_directions_per_thread)
        if self.horizon is not None and not (
            self.horizon in ("restart", "short")
            and self.aligned
            and self.compact
            and self.drop_frozen
            and self.early_system
            and self.wave_tiles == 1
            and not self.save_windows
            and not self.quiet_prefix
            and self.time_axis == "log"
            and not self.normalize_growth
            and self.move_boundaries
            and self.move_saves
            and not self.full_saves_control
            and not self.colour_control
            and not self.nested_control
            and not self.repeat_control
            and not self.sensitivity_budget
        ):
            raise ValueError("Use a compact untiled log-time horizon experiment")
        if type(self.merge_saves) is not bool or (self.merge_saves and not self.aligned):
            raise ValueError("Merged saves require the four aligned regimes")
        if self.passive_tau and not self.window_control:
            raise ValueError("Passive tau requires anchored sensitivity copies")
        if self.window_control and (
            self.max_directions_per_thread != 1
            or not self.compact
            or not self.early_system
            or not self.drop_frozen
            or self.quiet_prefix
            or self.save_windows
            or self.sensitivity_budget
            or self.full_saves_control
            or self.wave_tiles != 1
            or self.time_axis != "log"
        ):
            raise ValueError("An anchor requires compact, independent columns on the full log grid")
        if type(self.sensitivity_budget) is not int or self.sensitivity_budget < 0:
            raise ValueError("A nonnegative state budget is required")
        thread_limit(None, self.compact, self.max_directions_per_thread, self.sensitivity_budget)
        if self.normalize_growth and not (
            self.early_system and self.compact and self.split_quotients
        ):
            raise ValueError(
                "Growth normalization requires the compact pre-fluid system and stable quotients"
            )
        if self.time_axis not in ("log", "radiation", "horizon"):
            raise ValueError("Unknown time coordinate")
        if self.time_axis != "log" and not (self.aligned and self.compact and self.split_quotients):
            raise ValueError(
                "A transformed time requires aligned compact inputs and the stable quotients"
            )
        if self.quiet_prefix and (
            len(self.quiet_prefix) != 4
            or any(type(v) is not int or v < 0 for v in self.quiet_prefix)
            or self.save_windows
            or self.wave_tiles != 1
            or self.max_directions_per_thread != 1
            or not self.aligned
        ):
            raise ValueError(
                "Quiet rows require four intervals, independent seeds and an untiled grid"
            )
        if self.save_windows and (
            len(self.save_windows) != 4 or not self.aligned or self.wave_tiles != 1
        ):
            raise ValueError("Save windows require one ordered wave grid and all four phases")
        if type(self.wave_tiles) is not int or self.wave_tiles < 1:
            raise ValueError("Use a positive integer for the number of wave tiles")
        if (self.drop_frozen or self.early_system) and not self.aligned:
            raise ValueError("A reduced state requires phase-aligned integration")
        if self.stage_loop and self.fused:
            raise ValueError("Fused stages require an unrolled primal")
        if self.lu not in ("fp64", "fp32") or self.max_steps < 1:
            raise ValueError("Check factor precision and step budget")


def _phases(step, state, count, scan):
    """Serialize phase scratch while keeping the physical regime static.

    The RHS contains Python branches for each physical regime. Give XLA
    the same four specialized calls inside a switch and carry the small
    terminal state and the accumulated observables in a loop. The large
    temporary history returned by a solver never crosses a loop boundary.
    """
    if scan:
        branches = tuple(partial(step, i) for i in range(count))

        def advance(carry, index):
            return jax.lax.switch(index, branches, carry)

        end, work = jax.lax.scan(advance, state, jnp.arange(count, dtype=jnp.int32))
        return end, jnp.moveaxis(work, 0, -2)
    trials = []
    for i in range(count):
        state, work = step(i, state)
        trials.append(work)
    return state, jnp.stack(trials, -2)


def solve(
    waves,
    batch,
    options=Options(),
    *,
    value_ffi=None,
    controller="nominal",
    lane_output=False,
    reuse_padding=False,
):
    """Build a JAX function on the packed inputs returned by device.stages.encode.

    The original solver uses distinct tolerances above k=0.01 and
    k_limber_start. Sort by descending k and interleave independent
    cosmologies within each warp. The output returns to ABCMB mode order.
    """
    k_host = np.array(waves, dtype=np.float64)
    if (
        k_host.ndim != 1
        or k_host.size == 0
        or not np.isfinite(k_host).all()
        or np.any(k_host <= 0.0)
        or np.any(np.diff(k_host) <= 0.0)
        or batch < 1
    ):
        raise ValueError("Expected a positive increasing grid and a nonempty batch")
    if value_ffi is not None and (options.wave_tiles != 1 or options.save_windows):
        raise ValueError("Use a full static mode grid for the FP64 endpoint")
    response = controller in ("weighted_response", "shared_response")
    if options.horizon is not None and (
        value_ffi is not None
        or controller not in ("weighted_response", "nominal")
        or reuse_padding
        or lane_output
    ):
        raise ValueError("Use a standalone horizon test with the anchored or host solver")
    if reuse_padding and (
        controller != "weighted_response"
        or options.wave_tiles != 1
        or options.save_windows
        or not options.passive_tau
    ):
        raise ValueError("Reuse padded outputs only for anchored 164-mode responses")
    if lane_output and (
        controller != "shared_response"
        or options.wave_tiles != 1
        or options.save_windows
        or not options.passive_tau
    ):
        raise ValueError("Lane output requires a single shared-step group with passive tau")
    if response and not (
        value_ffi is None
        and options.compact
        and options.aligned
        and options.early_system
        and options.drop_frozen
        and options.split_quotients
        and options.lu == "fp32"
        and options.window_control
        and options.merge_saves
        and options.scan_phases
    ):
        raise ValueError("Use the compact anchored FP32 response on the full log-time grid")
    if (
        not response
        and controller != "nominal"
        and not (
            options.compact
            and options.aligned
            and options.drop_frozen
            and options.early_system
            and options.wave_tiles == 1
            and not options.save_windows
            and not options.window_control
            and isinstance(value_ffi, phase_precision.PhasePrecision)
            and value_ffi.code == "sss"
        )
    ):
        raise ValueError("Experimental controllers require the full compact SSS value grid")
    if options.wave_tiles > 1:
        from .tiles import schedule, tiled

        grid = schedule(k_host, options.wave_tiles, scales)
        template = _reader(k_host[grid[0][0]], batch, options)
        return tiled(template, k_host, batch, len(KEEP), options.aligned, grid)

    return _reader(
        k_host,
        batch,
        options,
        value_ffi=value_ffi,
        controller=controller,
        lane_output=lane_output,
        reuse_padding=reuse_padding,
    )


def _reader(
    k_host,
    batch,
    opts,
    *,
    value_ffi=None,
    controller="nominal",
    lane_output=False,
    reuse_padding=False,
):
    from . import source_control

    guarded = controller == "guarded"
    response = controller in ("weighted_response", "shared_response")
    rule = source_control.policy("weighted" if guarded or response else controller)
    metric = source_control.scales if rule["norm"] == "sources" else scales
    fac, weights = metric(k_host[::-1], batch)
    reader = phase_precision.bind(segment, value_ffi)
    if reuse_padding:
        reader = partial(reader, reuse_padding=True)
    if lane_output:
        reader = partial(reader, lane_output=True)
    if opts.horizon is not None:
        from . import horizon

        join = horizon.boundary(k_host[::-1])
    if guarded:
        from .step_limit import describe

        if describe().get("ceiling_scope") != "growth" or opts.time_axis != "log":
            raise ValueError("Use the tagged growth guard with log scale factor")
    if controller == "shared_response":
        from .step_limit import describe
        from .growth_guard import settings

        if describe().get("shared_steps") != settings():
            raise ValueError("Load the paired shared-step response overlay")
    if rule["ceiling"] == "first-save":
        from .step_limit import describe

        if describe().get("ceiling_scope") != "probe":
            raise ValueError("The adaptive prefix requires the verified step-probe overlay")
        reader = partial(reader, prefix_only=True)

    def evaluate(
        table, start, cut, initial, saves, *, tile_k=None, audit_skips=False, source_weights=None
    ):
        cols = initial.shape[0]
        if response and cols != 5:
            raise ValueError("The anchored response requires all four perturbation directions")
        direct = source_weights is not None
        if direct and (
            source_weights.shape != (batch, saves.shape[-1], 34)
            or source_weights.dtype != jnp.float64
            or saves.dtype != jnp.float64
            or initial.dtype != jnp.float64
            or cols != 1
            or not (opts.compact and opts.early_system and opts.drop_frozen and opts.aligned)
            or opts.time_axis != "log"
            or opts.normalize_growth
            or opts.save_windows
            or tile_k is not None
            or (
                value_ffi is not None
                and not (
                    isinstance(value_ffi, phase_precision.PhasePrecision)
                    and value_ffi.code == "sss"
                )
            )
            or opts.quiet_prefix
            or opts.full_saves_control
            or opts.window_control
            or opts.storage_control
            or opts.directed_control
            or opts.lu != "fp64"
        ):
            raise ValueError("Physical source saves require a compact FP64 or SSS value grid")
        if opts.quiet_prefix and (cols != 5 or max(opts.quiet_prefix) > len(k_host)):
            raise ValueError("Quiet rows require four physical tangents and an in-bounds prefix")
        if initial.shape[1:] != (batch, len(k_host), 103) or start.shape != initial.shape[:-1]:
            raise ValueError("ABCMB modes do not match the static configuration")
        if (
            table.shape[:2] != (cols, batch)
            or saves.shape[:2] != (cols, batch)
            or cut.shape != start.shape
        ):
            raise ValueError("Incompatible input column layout")
        tab = events.nodes(table, opts.rate)
        upstream, constants = tab, None
        if opts.compact:
            from .compact import pack

            reduced, constants = pack(table, opts.rate)
            upstream = events.hermite_nodes(reduced, opts.rate)
        if opts.time_axis != "log":
            from .radiation_time import transform

            upstream = transform(upstream, opts.time_axis)
        k = jnp.asarray(k_host[::-1]) if tile_k is None else tile_k[::-1]
        scale = jnp.asarray(fac)[None, None, :, None]
        y = initial[:, :, ::-1] * scale
        start, cut = start[:, :, ::-1], cut[:, :, ::-1]
        times, valid = events.boundaries(tab, k, start, cut, opts.rate)
        valid &= jnp.all(jnp.diff(saves[0], axis=-1) > 0.0, -1)[:, None]
        valid &= (saves[0, :, :1] > start[0]) & (saves[0, :, -1:] == 0.0)
        valid &= jnp.all(jnp.isfinite(tab), axis=(1, 2, 3))[:, None]
        if direct:
            valid &= jnp.all(source_weights[..., 0] == saves[0], axis=1)[:, None]
            valid &= jnp.all(jnp.isfinite(source_weights), axis=(1, 2))[:, None]
        if opts.horizon is not None:
            if direct or tile_k is not None or audit_skips:
                raise ValueError("Use a complete unmodified observation grid")
            y, times, first_work, domain = horizon.start_interval(
                opts, reader, tab, upstream, constants, k, join, y, times, cut, saves, weights
            )
            valid &= domain
        if not opts.aligned:
            if cols > 1:
                raise ValueError("Pointwise switching is a primal-only control")
            times = (start, times[-1])
        if not opts.move_boundaries:
            times = tuple(bound.at[1:].set(0.0) for bound in times)

        saved = saves[0, :, None, :]
        u = events.sample(tab, saves[0], opts.rate) if cols > 1 else None
        shape = (cols, batch, k.size, saves.shape[-1])
        merged = opts.merge_saves and cols > 1
        total = (
            merged_saves.start(shape, y.dtype)
            if merged
            else jnp.zeros((*shape, 5 if direct else len(KEEP)), y.dtype)
        )
        direction_times = saves if opts.move_saves else jnp.zeros_like(saves)
        count = jnp.zeros_like(start[0], dtype=jnp.int32)
        intervals = tuple(itertools.pairwise(times))

        def step(phase, state):
            y, total, count, valid = state
            left, right = intervals[phase]
            # Zero-length late intervals are no-ops for modes below threshold.
            # Padding repeats endpoints. The reader consumes all save indices
            # inside each accepted step and returns the endpoint independently.
            lo, hi = left[0, ..., None], right[0, ..., None]
            active = (hi > lo) & (saved >= lo) & ((saved < hi) | (hi == 0.0))
            pars = jnp.stack(
                [
                    jnp.broadcast_to(k, cut[0].shape),
                    jnp.full_like(cut[0], phase if opts.aligned else -1.0),
                    cut[0],
                ],
                -1,
            )
            before = events.translate(y, k, left, tab, opts.rate, phase, -1.0)
            reduced = system_key(phase, early=opts.early_system, late=opts.drop_frozen)
            integrate = partial(
                grouped,
                reader,
                upstream,
                constants=constants,
                limit=thread_limit(
                    reduced,
                    opts.compact,
                    opts.max_directions_per_thread,
                    opts.sensitivity_budget,
                ),
                phase=reduced,
                quiet=opts.quiet_prefix[phase] if opts.quiet_prefix else 0,
                audit_skips=audit_skips,
                time_axis=opts.time_axis,
                normalize_growth=opts.normalize_growth and reduced == "early",
                colour_control=opts.colour_control,
                nested_control=opts.nested_control,
                full_saves_control=opts.full_saves_control,
                repeat_control=opts.repeat_control,
                window_control=opts.window_control,
                passive_tau=opts.passive_tau,
                shared_steps=controller == "shared_response",
                directed_control=opts.directed_control,
                storage_control=opts.storage_control and reduced == "early",
                split_quotients=opts.split_quotients,
                stage_loop=opts.stage_loop,
                fused=opts.fused,
                lu=opts.lu,
                tighten=opts.tighten,
                max_steps=opts.max_steps,
                **({"prefix_only": True} if guarded and reduced == "early" else {}),
                **({"source_weights": source_weights} if direct else {}),
            )
            if opts.save_windows:
                from .windows import packed

                after, history, work = packed(
                    integrate,
                    before,
                    pars,
                    weights,
                    lo,
                    hi,
                    saved,
                    active,
                    opts.save_windows[phase],
                )
            else:
                t = jnp.concatenate((lo, jnp.clip(saved, lo, hi), hi), -1)
                after, history, work = integrate(before, t, pars, weights)
                history = history[..., 1:-1, :]
            # A single-precision primal exits modax as FP32, while restoring
            # frozen fields writes into a full-width FP64 state. Match the
            # scan carry at the boundary without changing the integrator.
            y = events.translate(after, k, right, tab, opts.rate, phase, 1.0).astype(y.dtype)
            valid &= (work[..., 2] < opts.max_steps) & jnp.all(jnp.isfinite(y), axis=(0, 3))
            count += jnp.sum(active, axis=-1, dtype=jnp.int32)
            if reduced is not None and not direct:
                history = restore_fields(history, before, reduced, opts.compact)
            if merged:
                total = merged_saves.add(total, history, active)
            else:
                moving = events.moving_saves(history, k, u, direction_times, phase)
                total += jnp.where(active[None, ..., None], moving, 0.0)
            return (y, total, count, valid), work

        (_, total, count, valid), work = _phases(
            step, (y, total, count, valid), len(intervals), opts.scan_phases
        )
        if merged:
            phase_ids = merged_saves.regions(times, saved)
            total = merged_saves.finish(total, k, u, direction_times, phase_ids)
        if opts.horizon is not None:
            work = jnp.concatenate((first_work[:, :, None], work), axis=2)
        accepted = jnp.sum(work[..., 0], -1, dtype=jnp.int32)
        rejected = jnp.sum(work[..., 1], -1, dtype=jnp.int32)
        valid &= (count == saves.shape[-1]) & jnp.isfinite(total).all(axis=(0, 3, 4))
        valid &= (accepted > 0) & (accepted + rejected < opts.max_steps)
        status = jnp.stack([(~valid).astype(jnp.int32), accepted + rejected, rejected, count], -1)
        if opts.window_control:
            follower = jnp.sum(work[..., 5], -1, dtype=jnp.int32)
            valid &= (follower > 0) & (follower < opts.max_steps)
            status = status.at[..., 0].set((~valid).astype(jnp.int32))
        result = jnp.where(valid[None, ..., None, None], total / scale[..., None], jnp.nan)
        return result[:, :, ::-1], status[:, ::-1], work[:, ::-1]

    return evaluate
