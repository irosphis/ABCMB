"""Decompose physical steps, repeated primal solves, and inactive lanes in a Rodas5P batch."""

import argparse
import json
from pathlib import Path

import numpy as np

from .quiet import layout


def attempts(work):
    count = np.asarray(work)
    if count.ndim != 4 or count.shape[-2:] != (4, 3) or not np.issubdtype(count.dtype, np.integer):
        raise ValueError("Expected per-mode accepted, rejected and loop counts")
    if np.any(count < 0) or np.any(count[..., 0] + count[..., 1] != count[..., 2]):
        raise ValueError("Invalid Rodas5P control counts")
    return count[..., 2].astype(np.int64)


def floor(edges, work, step, *, first_save=None, uncapped=0):
    """Minimum accepted steps imposed by one ceiling in log scale factor.

    This uses the physical interval endpoints and includes zero-duration
    intervals. Allow one floating point ulp near exact multiples.
    The first two or all four intervals of a follower can be uncapped.
    """
    times = np.asarray(edges)
    expected = (5, *np.shape(work)[:2])
    if (
        uncapped not in (0, 2, 4)
        or times.shape != expected
        or not np.isfinite(times).all()
        or not np.isfinite(step)
        or step <= 0
    ):
        raise ValueError("Invalid interval edges")
    width = np.diff(times, axis=0).transpose(1, 2, 0)
    if np.any(width < 0):
        raise ValueError("Reversed interval")
    lower = np.ceil(np.nextafter(width / step, -np.inf)).astype(np.int64)
    if first_save is not None:
        first = np.asarray(first_save)
        if first.shape != times.shape[1:2] or not np.isfinite(first).all():
            raise ValueError("Expected the first source time per cosmology")
        left, right = (x.transpose(1, 2, 0) for x in (times[:-1], times[1:]))
        boundary = np.clip(first[:, None, None], left, right)
        # Count an unrestricted prefix as at least one accepted step.
        # Any crossing step starting less than one ceiling away also
        # has to fit the original ceiling.
        tail = np.ceil(np.nextafter((right - boundary) / step, -np.inf)).astype(np.int64)
        lower = np.where(boundary - left > step, 1 + tail, lower)
    if uncapped:
        lower[..., :uncapped] = width[..., :uncapped] > 0
    if np.any(lower > work[..., 0]):
        raise ValueError("Accepted work below the imposed minimum")
    totals = attempts(work).sum((0, 1))
    counts = lower.sum((0, 1))
    return dict(
        ceiling=[None] * uncapped + [step] * (4 - uncapped) if uncapped else step,
        attempted=totals.tolist(),
        accepted=work[..., 0].sum((0, 1)).tolist(),
        mandatory=counts.tolist(),
        mandatory_total=int(counts.sum()),
        minimum_to_attempts=float(counts.sum() / totals.sum()),
    )


def anchored_totals(work):
    """Every physical mode has one full trajectory and three cheaper copies."""
    if np.ndim(work) != 4 or np.shape(work)[-2:] != (4, 6):
        raise ValueError("Expected per-phase anchor and follower work")
    lead, other = attempts(work[..., :3]), attempts(work[..., 3:])
    launch = lead + 3 * other
    return dict(
        anchor=lead.sum((0, 1)).tolist(),
        follower=other.sum((0, 1)).tolist(),
        trajectory_attempts=int(launch.sum()),
        counterfactual_at_full_steps=int(lead.sum() * 4),
    )


def count_lanes(physical, copies, block=32, prefix=0):
    """Count iterations using the slowest lane of each warp, including partial warps."""
    if physical.ndim != 2 or copies not in (1, 2, 4) or block <= 0:
        raise ValueError("Expected two axes, a positive block and an exact partition")
    n, m = physical.shape
    ordered = physical[:, ::-1].T.reshape(-1)
    rows = np.repeat(ordered, copies)
    if prefix:
        if copies != 4:
            raise ValueError("Elision requires one tangent per copy")
        keep, _, _ = layout(m, n * copies, prefix)
        rows = rows[keep]
    width = min(block, 32)
    if block % width:
        raise ValueError("Handle each block's partial warp separately")
    warps = np.pad(rows, (0, -len(rows) % width)).reshape(-1, width)
    peak = warps.max(-1)
    issued = int(peak.sum()) * 32
    useful = int(rows.sum())
    return dict(
        lanes=len(rows),
        blocks=-(-len(rows) // block),
        warp_iterations=int(peak.sum()),
        trajectory_attempts=useful,
        maximum=int(peak.max()),
        lane_slots=issued,
        useful_fraction=useful / issued if issued else 0.0,
    )


def census(work, arm, structure, *, hardware=None, prefix=(0, 0, 0, 0)):
    """Count structural work for one synchronized dispatch, without modelling its latency."""
    a = attempts(work)
    if arm not in ("union", "early", "budget") or len(prefix) != 4:
        raise ValueError("Unknown layout or incomplete prefix")
    keys = ("early", "early", "fluid", "streaming")
    entries = []
    for i, phase in enumerate(keys):
        matrix = "union" if arm == "union" and i < 2 else phase
        row = (
            structure["budgeted"][matrix]
            if arm == "budget"
            else structure["matrix"]["abcmb_" + matrix]
        )
        copies = row["copies"]
        block = 32
        if hardware is not None:
            device = hardware[i]
            block = int(np.prod(device["block"]))
            if copies != device["copies_per_mode"] or 4 != copies * device["directions_per_thread"]:
                raise ValueError("Mismatched kernel")
        lanes = count_lanes(a[..., i], copies, block, prefix[i])
        physical = int(a[..., i].sum())
        launched = lanes["trajectory_attempts"]
        solves = 8 * launched * (1 + row["directions_per_thread"])
        entry = dict(
            physical_attempts=physical,
            stage_solves=solves,
            off_diagonal_products=solves * row["off_diagonal"],
            **lanes,
        )
        if hardware is not None:
            sms = device["multiprocessors"]
            available = sms * device["threads_per_sm"]
            ceiling = min(lanes["lanes"], sms * device["resident_blocks_per_sm"] * block)
            entry["simultaneous_thread_fraction_upper_bound"] = ceiling / available
            entry["minimum_dispatch_waves"] = -(
                -lanes["blocks"] // (sms * device["resident_blocks_per_sm"])
            )
        entries.append(entry)
    sums = {
        k: sum(e[k] for e in entries)
        for k in (
            "physical_attempts",
            "trajectory_attempts",
            "warp_iterations",
            "lane_slots",
            "off_diagonal_products",
            "stage_solves",
        )
    }
    return dict(phases=entries, totals=sums)


def analyze(folder, structure):
    path = folder / "pipelinesingle"
    profile = json.loads((path / "summary.json").read_text())["regimes"]
    result = {}
    for arm in ("union", "early", "budget"):
        records = []
        for i in range(6):
            with np.load(path / f"regime_{arm}_{i:03d}.npz", allow_pickle=False) as f:
                report = census(f["work"], arm, structure, hardware=profile["resources"][arm])
            watch = profile["runs"][i][arm]
            if report["totals"]["physical_attempts"] != watch["attempts"]:
                raise ValueError("Solver counters changed")
            records.append(dict(seconds=watch["s"], **report))
        total = {k: sum(r["totals"][k] for r in records) for k in records[0]["totals"]}
        total["lane_fill"] = total["trajectory_attempts"] / total["lane_slots"]
        total["mean_s"] = float(np.mean([r["seconds"] for r in records]))
        result[arm] = dict(totals=total, dispatches=records)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    structure = json.loads(Path(__file__).with_name("hierarchy-work.json").read_text())
    results = analyze(args.folder, structure)
    args.dest.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for key, data in results.items():
        print(key, data["totals"])
