"""Recover synchronized timing and phase costs for matched live gradient schedules."""

import numpy as np
from . import growth_guard, mode_budget
from .optics_record import ratio
from .residual_record import read
from .shared_force import ORDERS, work_sums


def check(root, log, original, new, fp64, scales):
    from .band_force_report import compare, validate

    kernel = log["kernel"]
    base = read(root / "compile_together.json")
    shared = read(root / "compile_shared.json")
    if (
        shared["variant"] != "shared"
        or shared["kernel"] != kernel
        or kernel.get("shared_steps") != growth_guard.settings()
        or mode_budget.check_physical(log["evolution_profile"]) != "guarded164"
        or not log["options"]["passive_tau"]
        or log["controller"] != "shared_response"
    ):
        raise ValueError("Missing the shared growth guard or the passive optical-depth rule")
    a, b = ([p["sha256"] for p in item["images"]] for item in (base, shared))
    if len(a) != 3 or len(b) != 3 or a[0] == b[0] or a[1:] != b[1:]:
        raise ValueError("Only the early CUDA image should change")
    phases = ("all", "passive", "shared")
    compare_times = []
    work = []
    bits = []
    for i, order in enumerate(ORDERS):
        row = log["calls"][str(i)]
        pair = row["response_comparison"]
        cost = pair["seconds"]
        counters = pair["counters"]
        if tuple(pair["order"]) != order or cost["shared"] != row["evolution_s"]:
            raise ValueError("Unexpected paired solver order or duration")
        for name, path in (("all", "original"), ("shared", "dual")):
            with np.load(root / "band-force" / f"{path}_{i:03d}.npz", allow_pickle=False) as f:
                validate(f["c"], f["parts"], f["grad"], f["stats"])
                w = f["work"]
                if work_sums(w) != counters[name]:
                    raise ValueError("Changed adaptive counters")
                np.testing.assert_array_equal(
                    w[..., 0].sum(-1) + w[..., 1].sum(-1), f["stats"][..., 1]
                )
                if name == "shared":
                    np.testing.assert_array_equal(w[..., :3], w[..., 3:6])
        for k in ("leader", "follower"):
            np.testing.assert_array_equal(counters["all"][k], counters["passive"][k])
        np.testing.assert_array_equal(
            np.subtract(counters["all"]["total"], counters["passive"]["total"]),
            pair["skipped_by_phase"],
        )
        compare_times.append(
            [*(cost[k] for k in phases), pair["original_columns_s"], row["columns_s"]]
        )
        work.append([counters[k]["total"] for k in phases])
        bits.append(pair["bitwise_changes_by_column"])
    hot = np.asarray(compare_times)[2:]
    if not (np.isfinite(hot).all() and (hot > 0).all()) or np.shape(bits) != (6, 5):
        raise ValueError("Missing timing or FP64 history checks")
    old, skip, matched, proj, other = hot.T
    return dict(
        controller=log["controller"],
        guard=kernel["shared_steps"],
        shared_images=b,
        shared_image_build_s=shared["elapsed_s"],
        bitwise_changes_by_column=np.sum(bits, axis=0).tolist(),
        phases=list(phases),
        attempts_by_phase=np.sum(work, axis=0).tolist(),
        timings_s=compare_times,
        timing_fields=["all", "passive", "shared", "all_columns", "shared_columns"],
        mean_s=hot.mean(axis=0).tolist(),
        all_over_passive=ratio(old, skip),
        passive_over_shared=ratio(skip, matched),
        all_over_shared=ratio(old, matched),
        all_over_shared_with_projection=ratio(old + proj, matched + other),
        fp64_to_original=compare(fp64, original, scales),
        original_to_shared=compare(original, new, scales),
    )
