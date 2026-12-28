"""ABCMB scalar evolution with shared HyRex tables and modax Rodas5P."""

import itertools
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from . import events
from .groups import grouped, sizes
from .hierarchy import KEEP
from .reader import scales, segment


@dataclass(frozen=True)
class Options:
    rate: int = 512
    aligned: bool = True
    compact: bool = False
    drop_frozen: bool = False
    max_directions_per_thread: int | None = None
    stage_loop: bool = False
    fused: bool = True
    lu: str = "fp64"
    tighten: float = 1.0
    max_steps: int = 2048
    # Negative controls for the event derivative tests.
    move_boundaries: bool = True
    move_saves: bool = True

    def __post_init__(self):
        sizes(0, self.max_directions_per_thread)
        if self.drop_frozen and not self.aligned:
            raise ValueError("A reduced state requires phase-aligned integration")
        if self.stage_loop and self.fused:
            raise ValueError("Fused stages require an unrolled primal")
        if self.lu not in ("fp64", "fp32") or self.max_steps < 1:
            raise ValueError("Check factor precision and step budget")


def solve(waves, batch, options=Options()):
    """Build a JAX function on the packed inputs returned by device.stages.encode.

    The original solver uses distinct tolerances above k=0.01 and
    k_limber_start. Sort by descending k and interleave independent
    cosmologies within each warp. The output returns to ABCMB mode order.
    """
    opts = options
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
    fac, weights = scales(k_host[::-1], batch)

    def evaluate(table, start, cut, initial, saves):
        cols = initial.shape[0]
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
        k = jnp.asarray(k_host[::-1])
        scale = jnp.asarray(fac)[None, None, :, None]
        y = initial[:, :, ::-1] * scale
        start, cut = start[:, :, ::-1], cut[:, :, ::-1]
        times, valid = events.boundaries(tab, k, start, cut, opts.rate)
        valid &= jnp.all(jnp.diff(saves[0], axis=-1) > 0.0, -1)[:, None]
        valid &= (saves[0, :, :1] > start[0]) & (saves[0, :, -1:] == 0.0)
        valid &= jnp.all(jnp.isfinite(tab), axis=(1, 2, 3))[:, None]
        if not opts.aligned:
            if cols > 1:
                raise ValueError("Pointwise switching is a primal-only control")
            times = (start, times[-1])
        if not opts.move_boundaries:
            times = tuple(bound.at[1:].set(0.0) for bound in times)

        saved = saves[0, :, None, :]
        u = events.sample(tab, saves[0], opts.rate) if cols > 1 else None
        total = jnp.zeros((cols, batch, k.size, saves.shape[-1], len(KEEP)), y.dtype)
        count = jnp.zeros_like(start[0], dtype=jnp.int32)
        trials = []
        for phase, (left, right) in enumerate(itertools.pairwise(times)):
            # Zero-length late intervals are no-ops for modes below threshold.
            # Padding repeats endpoints. The reader consumes all save indices
            # inside each accepted step and returns the endpoint independently.
            lo, hi = left[0, ..., None], right[0, ..., None]
            t = jnp.concatenate((lo, jnp.clip(saved, lo, hi), hi), -1)
            pars = jnp.stack(
                [
                    jnp.broadcast_to(k, cut[0].shape),
                    jnp.full_like(cut[0], phase if opts.aligned else -1.0),
                    cut[0],
                ],
                -1,
            )
            before = events.translate(y, k, left, tab, opts.rate, phase, -1.0)
            after, history, work = grouped(
                segment,
                upstream,
                before,
                t,
                pars,
                weights,
                constants=constants,
                limit=opts.max_directions_per_thread,
                phase=phase if opts.drop_frozen and phase >= 2 else None,
                stage_loop=opts.stage_loop,
                fused=opts.fused,
                lu=opts.lu,
                tighten=opts.tighten,
                max_steps=opts.max_steps,
            )
            y = events.translate(after, k, right, tab, opts.rate, phase, 1.0)
            trials.append(work)
            valid &= (work[..., 2] < opts.max_steps) & jnp.all(jnp.isfinite(y), axis=(0, 3))
            active = (hi > lo) & (saved >= lo) & ((saved < hi) | (hi == 0.0))
            count += jnp.sum(active, axis=-1, dtype=jnp.int32)
            moving = events.moving_saves(
                history[..., 1:-1, :],
                k,
                u,
                saves if opts.move_saves else jnp.zeros_like(saves),
                phase,
            )
            total += jnp.where(active[None, ..., None], moving, 0.0)
        work = jnp.stack(trials, -2)
        accepted = jnp.sum(work[..., 0], -1, dtype=jnp.int32)
        rejected = jnp.sum(work[..., 1], -1, dtype=jnp.int32)
        valid &= (count == saves.shape[-1]) & jnp.isfinite(total).all(axis=(0, 3, 4))
        valid &= (accepted > 0) & (accepted + rejected < opts.max_steps)
        status = jnp.stack([(~valid).astype(jnp.int32), accepted + rejected, rejected, count], -1)
        result = jnp.where(valid[None, ..., None, None], total / scale[..., None], jnp.nan)
        return result[:, :, ::-1], status[:, ::-1], work[:, ::-1]

    return evaluate
