"""Time repeated Rodas interpolation on a matched 48-position live response."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from reference.samples import NAMES

from . import band_force, events, save_cost, step_limit
from .evolution import solve
from .measure import begin, digest, measured, save, snapshot
from .warp_cost import verify


def slots(boundaries, saves, work):
    """Count equal adjacent knots on the FP64 request grids sent to the four intervals.

    Exclude the initial condition and all zero-attempt copies. Padding is
    counted before conversion to the internal time precision. The duplicate
    predicate in the generated kernel uses the actual internal times.
    """
    if (
        saves.ndim != 2
        or boundaries.shape != (*work.shape[:2], 5)
        or work.shape[2:] != (4, 7)
        or len(saves) != len(work)
        or not np.all(np.diff(saves, axis=-1) > 0)
        or np.any(np.diff(boundaries, axis=-1) < 0)
    ):
        raise ValueError("Expected a rising observation clock and four aligned intervals")
    counts, repeats = [], []
    for j in range(4):
        lo, hi = boundaries[..., j, None], boundaries[..., j + 1, None]
        interior = np.clip(saves[:, None, :], lo, hi)
        requests = np.concatenate((interior, hi), axis=-1)
        copies = work[..., j, :]
        anchor = (copies[..., 2] > 0).astype(np.int64)
        followers = 3 * (copies[..., 5] > 0) - (copies[..., 6] > 0)
        total = anchor + followers
        # The marker after the initial condition is lo for the anchor
        # and the first requested time for all three followers.
        first = anchor * (requests[..., 0] == lo[..., 0]) + followers
        same = np.count_nonzero(np.diff(requests, axis=-1) == 0, axis=-1)
        counts.append(int(total.sum() * (requests.shape[-1] + 1)))
        repeats.append(int((first + same * total).sum()))
    return dict(requests=counts, repeated=repeats)


def summarize(calls):
    if len(calls) != 6:
        raise ValueError("Expected six paired groups")
    for i, row in enumerate(calls):
        pair = ["standard", "reuse"][:: (-1 if i % 2 else 1)]
        if row["order"] != pair + pair[::-1]:
            raise ValueError("Missing balanced timings")
    timing = np.array([[row["seconds"][k] for k in ("standard", "reuse")] for row in calls])
    if timing.shape != (6, 2, 2) or not np.all(np.isfinite(timing) & (timing > 0)):
        raise ValueError("Invalid physical clocks")
    costs = timing[2:].mean(axis=-1)
    a, b = costs.mean(0)
    count, repeat = (np.sum([r[n] for r in calls], axis=0) for n in ("requests", "repeated"))
    return dict(
        standard_s=float(a),
        reuse_s=float(b),
        ratio=float(a / b),
        paired_ratios=(costs[:, 0] / costs[:, 1]).tolist(),
        requests=count.tolist(),
        repeated=repeat.tolist(),
        fraction=float(repeat.sum() / count.sum()),
        changed_bits=np.sum([row["changes"] for row in calls], axis=0).tolist(),
        exact=all(not any(row["changes"]) for row in calls),
    )


def verify_images(out):
    """Require distinct CUDA implementations of the same three systems."""
    names = ("compile_together.json", "compile_padding.json")
    builds = [json.loads((out / path).read_text()) for path in names]
    for build, variant in zip(builds, ("together", "reuse-padding"), strict=True):
        if (
            build["variant"] != variant
            or build["precision"] != "single"
            or build["kernel"].get("padded_outputs") != "probe"
            or [x["phase"] for x in build["images"]] != [0, 2, 3]
        ):
            raise ValueError("Incompatible padding compiler record")
    original, reduced = builds
    if any(original[key] != reduced[key] for key in ("target", "kernel")):
        raise ValueError("Mismatched overlay or device")
    for a, b in zip(original["images"], reduced["images"], strict=True):
        if any(a[k] != b[k] for k in ("states", "params", "copies", "threads")):
            raise ValueError("CUDA work decomposition changed")
        if a["sha256"] == b["sha256"]:
            raise ValueError("Identical binaries cannot measure the reuse guard")
    return {build["variant"]: [row["sha256"] for row in build["images"]] for build in builds}


def replay(out):
    """Rebuild reported totals from all 48 saved sets of clocks, decisions and costs."""
    data = json.loads((out / "summary.json").read_text())
    if data["binaries"] != verify_images(out.parent):
        raise ValueError("Inconsistent CUDA fingerprints")
    if data["input_sha256"] != band_force.MATCHED or len(data["calls"]) != 6:
        raise ValueError("Missing matched inputs")
    calls, positions = [], []
    for i in range(6):
        row = data["calls"][str(i)]
        with np.load(out / f"group_{i:03d}.npz", allow_pickle=False) as f:
            verify(f["stats"], f["work"], 500)
            if f["work"].shape != (8, 164, 4, 7) or f["saves"].shape != (8, 500):
                raise ValueError("Unexpected experiment dimensions")
            counts = slots(f["edges"], f["saves"], f["work"])
            positions.append(f["rows"])
        if any(row[k] != v for k, v in counts.items()):
            raise ValueError("Reported clipping differs from the physical records")
        if len(row["changes"]) != 5 or any(n < 0 for n in row["changes"]):
            raise ValueError("Missing bit comparison")
        calls.append(row)
    report = summarize(calls)
    if digest(np.stack(positions)) != band_force.MATCHED or report != data["comparison"]:
        raise ValueError("Paired timings or ordering changed")
    return report


def run(positions, out):
    import modax

    modax.set_precision("single")
    log = begin(out, "padding", ["modax-solvers", "numba-enzyme-cuda"])
    log["binaries"] = verify_images(out.parent)
    info = step_limit.describe()
    if info.get("padded_outputs") != "probe":
        raise ValueError("Expected the paired padding overlay")
    opts = band_force.options(info, passive_tau=True)
    ids, x, _ = band_force.selected_batches(positions, NAMES, 6)
    if x.shape != (6, 8, 27) or digest(x) != band_force.MATCHED:
        raise ValueError("Use the matched 48 positions")
    log.update(
        kernel=info,
        input_sha256=digest(x),
        batch=8,
        rounds=ids.tolist(),
        names=NAMES,
        controller="weighted_response",
        passive_tau=True,
    )
    solver, cpu, prep, baseline, _, _, _ = band_force.build_physics(x[0, :, :6], opts, out, log)
    grid = np.asarray(solver.model.PE.k_axis_perturbations)
    candidate = jax.jit(solve(grid, 8, opts, controller="weighted_response", reuse_padding=True))
    methods = dict(standard=baseline, reuse=candidate)

    @jax.jit
    def boundaries(table, start, cut):
        tab = events.nodes(table, opts.rate)
        edges, ok = events.boundaries(tab, jnp.asarray(grid), start, cut, opts.rate)
        return jnp.stack([e[0] for e in edges], axis=-1), ok

    log["first_s"] = {}
    records = []
    for i, group in enumerate(x):
        host = cpu(group[:, :6])
        p = jax.block_until_ready(prep(jax.device_put(host, solver.gpu))[0])
        edges, ok = jax.device_get(boundaries(*p[:3]))
        if not np.all(ok):
            raise ArithmeticError("Invalid physical boundaries")
        if i == 0:
            for key, call in methods.items():
                cold, log["first_s"][key] = measured(call, *p)
                del cold
        order = list(methods)[:: (-1 if i % 2 else 1)]
        order += order[::-1]
        timing = {k: [] for k in methods}
        kept = {}
        for key in order:
            result, dt = measured(methods[key], *p)
            timing[key].append(dt)
            if key not in kept:
                kept[key] = result
            del result
        a, b = kept["standard"], kept["reuse"]
        if a[0].shape != (5, 8, 164, 500, 25) or a[0].devices() != {solver.gpu}:
            raise ValueError("Unexpected response history")
        valid, absolute, relative = jax.device_get(save_cost.differences(a, b))
        changes = np.asarray(save_cost.differing_bits(a[0], b[0]))
        if not valid or not np.isfinite(relative).all() or not np.isfinite(absolute).all():
            raise ArithmeticError("Divergent integration work or invalid history")
        stats, work = jax.device_get(a[1:])
        verify(stats, work, 500)
        saves = np.asarray(p[-1][0])
        counts = slots(edges, saves, work)
        save(out, f"group_{i:03d}", rows=group, stats=stats, work=work, edges=edges, saves=saves)
        row = dict(
            order=order,
            seconds=timing,
            changes=changes.tolist(),
            max_abs=absolute.tolist(),
            relative=relative.tolist(),
            **counts,
            peak_bytes=solver.gpu.memory_stats()["peak_bytes_in_use"],
        )
        log["calls"][str(i)] = row
        records.append(row)
        snapshot(out, log)
        print("Paired intervals", i, timing, row["changes"], flush=True)
        del a, b, kept, p
    log.update(end=time.time(), comparison=summarize(records))
    snapshot(out, log)
    print(json.dumps(replay(out)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("positions", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.positions, args.out)
