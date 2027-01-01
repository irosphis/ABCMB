"""Paired physical evolution measurements before launching a split HMC trajectory."""

from dataclasses import replace
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .evolution import solve
from .measure import digest


@jax.jit
def differences(left, right):
    h, stats, counts = left
    other, code, work = right
    if h.ndim != 5 or h.shape != other.shape or h.shape[0] != 5:
        raise ValueError("Compare one primal and four physical columns")
    ok = jnp.all(stats == code) & jnp.all(counts == work)
    ok &= jnp.all((stats[..., 0] == 0) & (stats[..., 3] == h.shape[-2]))
    axes = (1, 2, 3, 4)
    error = other - h
    absolute = jnp.max(jnp.abs(error), axis=axes)
    relative = jnp.sqrt(jnp.sum(error**2, axis=axes) / jnp.maximum(jnp.sum(h**2, axis=axes), 1e-60))
    return ok, absolute, relative


def passive_work(control, reduced):
    """Verify the two controller cohorts and count avoided optical-depth iterations."""
    if control.shape[-1] != 6 or reduced.shape != (*control.shape[:-1], 7):
        raise ValueError("Missing anchor, follower or skipped iteration counts")
    np.testing.assert_array_equal(reduced[..., :6], control)
    saved = reduced[..., 6]
    if not np.all((saved == 0) | (saved == control[..., 5])) or np.any(control < 0):
        raise ArithmeticError("A passive row must omit a complete sibling")
    baseline = control[..., 2] + 3 * control[..., 5]
    return dict(
        full_attempts=int(baseline.sum()),
        reduced_attempts=int((baseline - saved).sum()),
        skipped_by_phase=saved.sum(axis=(0, 1)).tolist(),
        skipped_rows_by_phase=(saved > 0).sum(axis=(0, 1)).tolist(),
    )


@jax.jit
def differing_bits(h, other):
    """Count signed zero and other bit changes separately from numerical agreement."""
    if h.dtype != jnp.float64 or h.shape != other.shape or h.dtype != other.dtype:
        raise ValueError("Compare matching FP64 histories")
    return jnp.count_nonzero(h.view(jnp.uint64) != other.view(jnp.uint64), axis=(1, 2, 3, 4))


def compare(rows, groups, prepare, waves, opts, *, passive=False, controller="nominal"):
    """Time synchronized solver calls on shared inputs. Never select a kernel from a draw."""
    if groups < 2 or groups % 2 or len(rows) % groups or rows.shape[1] != 6:
        raise ValueError("Use an even number of independent cosmology groups")
    batch = len(rows) // groups
    labels = ("all", "passive") if passive else ("separate", "merged")
    probe = rows.reshape(groups, batch, 6)
    report = dict(groups=groups, batch=batch, rows_sha256=digest(rows), setup={}, paired=[])
    if controller != "nominal":
        report["controller"] = controller
    methods = {}
    for index, sample in enumerate(probe):
        args = jax.block_until_ready(prepare(sample))
        if not index:
            for name in labels:
                config = (
                    replace(opts, passive_tau=name == "passive")
                    if passive
                    else replace(opts, merge_saves=name == "merged")
                )
                start = perf_counter()
                fn = (
                    jax.jit(solve(waves, batch, config, controller=controller))
                    .lower(*args)
                    .compile()
                )
                lowered = perf_counter()
                first = jax.block_until_ready(fn(*args))
                report["setup"][name] = dict(
                    compile_s=lowered - start,
                    first_s=perf_counter() - lowered,
                    temp_bytes=int(fn.memory_analysis().temp_size_in_bytes),
                )
                methods[name] = fn
                del first
        # Both solves use exactly the same physical buffers on this iteration.
        times, result = {}, {}
        for name in labels if index % 2 == 0 else labels[::-1]:
            start = perf_counter()
            result[name] = jax.block_until_ready(methods[name](*args))
            times[name] = perf_counter() - start
        left, right = (result[k] for k in labels)
        details = {}
        if passive:
            details = passive_work(*jax.device_get((left[-1], right[-1])))
            right = (*right[:2], right[-1][..., :6])
            if controller in ("weighted_response", "shared_response"):
                details.update(
                    bitwise_changes_by_column=np.asarray(differing_bits(left[0], right[0])).tolist()
                )
        ok, absolute, relative = jax.device_get(differences(left, right))
        if passive and np.any(absolute != 0):
            raise ArithmeticError("Passive rows changed the physical trajectory or a tangent")
        if not ok or not np.isfinite(relative).all() or not np.isfinite(absolute).all():
            raise ArithmeticError("Changed integration status, adaptive work or nonfinite output")
        report["paired"].append(
            dict(times_s=times, max_abs=absolute.tolist(), relative_l2=relative.tolist(), **details)
        )
        del left, right, result, args
    report["paired_speedup"] = [
        v["times_s"][labels[0]] / v["times_s"][labels[1]] for v in report["paired"]
    ]
    return report
