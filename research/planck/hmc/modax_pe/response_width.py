"""Measure a wider batch of live multi-column perturbation solves on identical inputs."""

from hashlib import sha256
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import passive
from .measure import measured
from .warp_cost import verify


def counts(work, width):
    """Model nonuniform step counts in the actual contiguous anchor, follower and tau cohorts."""
    if work.shape != (16, 164, 4, 7) or width not in (8, 16):
        raise ValueError("Expected two groups of eight with separate optical-depth accounting")
    a = work[:, ::-1].astype(np.int64)
    first, next_copy, skipped = a[..., 2], a[..., 5], a[..., 6]
    if np.any((skipped != 0) & (skipped != next_copy)) or np.any(a < 0):
        raise ValueError("Invalid passive step count")
    raw = np.stack((first, next_copy, next_copy, next_copy - skipped), axis=2)
    # The device vector is sorted by descending k, then cosmology, then direction.
    launches = raw.reshape(-1, width, 164, 4, 4).swapaxes(1, 2).reshape(-1, width * 164 * 4, 4)
    order = passive.order(launches.shape[1], separate=True)
    slots = launches[:, order].reshape(-1, 32, 4).max(axis=1).sum(axis=0) * 32
    return dict(attempts=raw.sum(axis=(0, 1, 2)).tolist(), warp_slots=slots.tolist())


def join(group):
    """Preserve the column dimension and the on-device order of every pair."""
    if (
        len(group) != 2
        or any(len(physical) != 5 for physical in group)
        or any(x.shape[:2] != (5, 8) for physical in group for x in physical)
    ):
        raise ValueError("Need the five packed physical inputs from each group")
    return tuple(jnp.concatenate(v, axis=1) for v in zip(*group, strict=True))


def fingerprint(result):
    """Copy eight rows at a time outside the clock, including all status and work entries."""
    h, status, work = result
    if h.shape != (5, 8, 164, 500, 25) or h.dtype != jnp.float64:
        raise ValueError("Unexpected history shape or precision")
    value = np.ascontiguousarray(h)
    if not np.isfinite(value).all():
        raise ArithmeticError("Invalid response history")
    s, w = jax.device_get((status, work))
    verify(s, w, 500)
    return sha256(memoryview(value)).hexdigest(), s, w


def compare(rows, prepare, narrow, options, grid, device):
    """Test two launches of eight and one of sixteen. Exclude host preparation and audits."""
    from .evolution import solve

    if rows.shape != (6, 8, 27) or not options.passive_tau:
        raise ValueError("Use all 48 matched positions and the exact passive shortcut")

    wide = jax.jit(solve(grid, 16, options, controller="weighted_response"))
    report = {"groups": [], "first_s": {}}
    for i in range(3):
        halves = [prepare(group) for group in rows[2*i:2*i+2]]
        full = jax.block_until_ready(join(halves))
        if i == 0:
            start = perf_counter()
            compiled = wide.lower(*full).compile()
            info = compiled.memory_analysis()
            memory = device.memory_stats()
            extra = info.temp_size_in_bytes + info.output_size_in_bytes - info.alias_size_in_bytes
            report["preflight"] = dict(
                compile_s=perf_counter()-start,
                live_bytes=memory["bytes_in_use"],
                limit_bytes=memory["bytes_limit"],
                estimated_additional_bytes=extra,
            )
            if memory["bytes_in_use"] + extra > 0.95 * memory["bytes_limit"]:
                report["skipped"] = "Estimated peak exceeds 95 percent of allocator limit"
                return report
            for label, call, arrays in (("eight", narrow, halves[0]), ("sixteen", wide, full)):
                result, report["first_s"][label] = measured(call, *arrays)
                del result

        timing = {"eight": [], "sixteen": []}
        order = ("eight", "sixteen") if i % 2 == 0 else ("sixteen", "eight")
        records = {}
        for label in order + order[::-1]:
            if label == "eight":
                runs = []
                elapsed = 0.0
                for half in halves:
                    result, dt = measured(narrow, *half)
                    elapsed += dt
                    runs.append(result)
                    del result
            else:
                result, elapsed = measured(wide, *full)
                h, s, w = result
                runs = [(h[:, sl], s[sl], w[sl]) for sl in (slice(0, 8), slice(8, 16))]
                del result, h, s, w
            timing[label].append(elapsed)
            if label not in records:
                checks = [fingerprint(r) for r in runs]
                signatures, stats, work = zip(*checks, strict=True)
                records[label] = signatures, np.concatenate(stats), np.concatenate(work)
            # Finish audit slices and free the result before timing the next call.
            jax.block_until_ready(runs)
            del runs
        a, b = records["eight"], records["sixteen"]
        exact = a[0] == b[0] and all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:], strict=True))
        report["groups"].append(dict(
            order=order + order[::-1], seconds=timing, exact=exact,
            eight=counts(a[2], 8), sixteen=counts(b[2], 16),
            history_sha256={label: data[0] for label, data in records.items()},
            peak_bytes=device.memory_stats()["peak_bytes_in_use"],
        ))
        print("Live width", i, exact, timing, flush=True)
        del halves, full
    report["exact"] = all(g["exact"] for g in report["groups"])
    mean = {k: float(np.mean([g["seconds"][k] for g in report["groups"]])) for k in timing}
    report["mean_s"] = mean
    report["ratio"] = mean["eight"] / mean["sixteen"]
    return report
