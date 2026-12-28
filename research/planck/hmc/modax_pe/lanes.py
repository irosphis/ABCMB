"""Scheduling facts from returned modax counters. No profiler estimates."""

import numpy as np


def summarize(work, stats, launch):
    """Use one warp per actual block, in descending k and row-major copy order.

    A warp executes a loop iteration while any lane has a step left. We
    count the corresponding padded lane slots assuming equal iteration
    cost. This excludes the other sources of divergence within a step.
    It is not a measurement of executed instructions or achieved occupancy.
    """
    if work.ndim != 4 or work.shape[2:] != (4, 3) or stats.shape != work.shape[:2] + (4,):
        raise ValueError("Expected four intervals and one status per mode")
    if np.any(work < 0) or np.any(stats[..., 0]):
        raise ArithmeticError("Invalid integration")
    np.testing.assert_array_equal(work[..., 0:2].sum((-2, -1)), stats[..., 1])
    np.testing.assert_array_equal(work[..., 1].sum(-1), stats[..., 2])
    if tuple(launch["block"]) != (32, 1, 1) or len(launch["grid"]) != 3:
        raise ValueError("This diagnostic assumes one warp per block")
    copies = launch.get("copies_per_mode", 1)
    if copies < 1:
        raise ValueError("Expected one or more primal copies")
    ms = int(launch["multiprocessors"])
    # The kernel sorts by decreasing wavenumber, then cosmology, then copy.
    iterations = work[:, ::-1, :, 2].transpose(1, 0, 2).reshape(-1, 4)
    threads = np.repeat(iterations, copies, axis=0).astype(np.int64)
    padded = 32 * ((len(threads) + 31) // 32)
    if padded != 32 * int(np.prod(launch["grid"])):
        raise ValueError("Saved geometry disagrees with loop counts")
    grid = np.pad(threads, ((0, padded - len(threads)), (0, 0))).reshape(-1, 32, 4)
    warps = np.max(grid, 1)
    used = threads.sum(0)
    available = warps.sum(0) * 32
    active = np.count_nonzero(warps, axis=0)
    return dict(
        trajectories=int(len(iterations)),
        copies_per_trajectory=int(copies),
        sm_count=ms,
        grid_warps=int(len(warps)),
        max_fraction_sms_with_block=float(min(ms, len(warps)) / ms),
        max_fraction_of_thread_slots=float(min(1.0, padded / (ms * launch["threads_per_sm"]))),
        padding=int(padded - len(threads)),
        physical_iterations=iterations.sum(0).astype(np.int64).tolist(),
        iterations_including_copies=used.tolist(),
        nonempty_warps=active.tolist(),
        longest_trajectory=warps.max(0).tolist(),
        loop_lane_fill=[
            int(a) / int(b) if b else None for a, b in zip(used, available, strict=True)
        ],
        total_loop_lane_fill=float(used.sum() / available.sum()) if available.sum() else None,
    )
