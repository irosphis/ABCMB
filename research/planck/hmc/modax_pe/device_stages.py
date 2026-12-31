"""Summarize paired stage measurements. No reconstruction of a sampler clock."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def paired(group, before, after, times):
    """A single comparison per held-out group, after averaging any within-group repeats."""
    t = np.asarray(times, dtype=float)
    if t.shape != (12, 2) or np.any(t <= 0) or not np.isfinite(t).all():
        raise ValueError("Require 12 paired, positive warm times")
    ratio = t[:, 0] / t[:, 1]
    rng = np.random.default_rng(1776)
    bounds = np.quantile(
        np.median(ratio[rng.integers(0, len(t), (20000, len(t)))], axis=1), [0.025, 0.975]
    )
    return dict(
        group=group,
        before=before,
        after=after,
        before_s=float(np.median(t[:, 0])),
        after_s=float(np.median(t[:, 1])),
        paired_median=float(np.median(ratio)),
        lo=float(bounds[0]),
        hi=float(bounds[1]),
        faster=int(np.count_nonzero(ratio > 1)),
        groups=len(t),
    )


def thermal(host, resident):
    if host["workers"] != 2 or resident["workers"] != 2 or host["layout"] != resident["layout"]:
        raise ValueError("Require the same host layout and two workers")
    split = paired(
        "CPU production and packing",
        "Eight pairs",
        "Two groups of eight",
        np.mean(host["trials"], axis=2),
    )
    t = resident["warm"]
    cpu = [v["rows_to_cpu_s"] + v["cpu_s"] + v["copy_unpack_s"] + v["cpu_encode_s"] for v in t]
    wide = [v["wide_s"] + v["wide_encode_s"] for v in t]
    deferred = [v["deferred_s"] + v["deferred_encode_s"] for v in t]
    start = "Thermal history through ODE inputs"
    native = paired(
        start, "CPU pairs + transfer", "Device, ordinary saves", np.column_stack((cpu, wide))
    )
    saves = paired(
        start, "CPU pairs + transfer", "Device, parallel saves", np.column_stack((cpu, deferred))
    )
    compare = paired(
        start, "Device, ordinary saves", "Device, parallel saves", np.column_stack((wide, deferred))
    )
    np.testing.assert_allclose(
        [r["paired_median"] for r in (split, native, saves, compare)],
        [
            host["paired_median"],
            resident["paired_median"],
            resident["deferred_paired"]["relative_to_cpu"],
            resident["deferred_paired"]["relative_to_wide"],
        ],
        rtol=1e-12,
        atol=0,
    )
    return [split, native, saves, compare]


def physical(batch, panels):
    cases = [batch["cold"], *batch["warm"]]
    passed = all(
        v["same_work_and_valid"]
        and all(np.isfinite(e) and 0 <= e <= 1e-9 for e in v["relative_l2"])
        for v in cases
    )
    if batch["qualified"] is not passed:
        raise ValueError("Perturbation qualification mismatch")
    if not passed and (
        batch["diagnostic"] is not True
        or panels["source_path"] != "compact"
        or not all(
            r["work_delta"][name] is True
            for r in cases
            for name in ("complete", "finite", "observer_zero")
        )
    ):
        raise ValueError("Projection measurement needs a separate valid source history")
    if panels["time_projection"] != {
        "rule": "legendre224",
        "first_wave": 384,
        "columns": 224,
        "full": 499,
        "basis_sha256": "c1a03744d64b6883d9e3ba014a4797a9dcae8f500bbcb90c01bfe7406a0aa260",
    } or panels["table_bytes"] != [1558987776, 977873664]:
        raise ValueError("Projection basis or saved size changed")
    if panels["methods"] != ["full", "panels"] or panels["order"] != ["TT", "TE", "EE"]:
        raise ValueError("Unexpected optical paths or spectrum order")
    if [v["index"] for v in panels["warm"]] != batch["groups"][1:]:
        raise ValueError("Projection input sequence changed")
    work = paired(
        "Perturbations through five fields",
        "Read compact states",
        "Emit inside solver",
        [[v["compact_s"], v["direct_s"]] for v in batch["warm"]],
    )
    optics = paired(
        "High-wave optical integral",
        "Full time sum",
        "Projected time panels",
        np.mean([v["trial_s"] for v in panels["warm"]], axis=2),
    )
    np.testing.assert_allclose(
        [work["paired_median"], optics["paired_median"]],
        [batch["paired_median"], panels["paired_median"]],
        rtol=1e-12,
        atol=0,
    )
    # A finite diagnostic time with changed adaptive work is not an equivalent run.
    return [work, optics] if passed else [optics]


def summarize(folder):
    def locate(name):
        file = folder / (name + ".json")
        if name == "time-panels-t4" and not file.exists():
            file = folder.parent / "projection" / file.name
        return file

    def load(name):
        return json.loads(locate(name).read_text())

    a, b = load("workers-colab"), load("thermal-t4")
    stages = [a, b]
    uses_spectra = locate("time-panels-t4").exists()
    if uses_spectra:
        c, d = load("physical-save-t4"), load("time-panels-t4")
        stages.extend([c, d])
    for item in stages:
        if (
            item["groups"] != [0, 1, 7, 13, 20, 26, 32, 39, 45, 51, 58, 64, 71]
            or item["stream_sha256"] != a["stream_sha256"]
            or item.get("width", 16) != 16
        ):
            raise ValueError("Different inputs or group layout")
    for item in stages[1:]:
        if item["backend"] != "gpu" or item["device"] != b["device"]:
            raise ValueError("Use measurements on the same GPU model")
    rows = thermal(a, b)
    if uses_spectra:
        rows.extend(physical(c, d))
    return b["device"], rows


def plot(path, device, records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    n = len(records)
    a, b, ink, sub = "#146A79", "#BA5421", "#102F49", "#375267"
    fig = plt.figure(figsize=(12.4, 3.42 + 0.86 * n), facecolor="#F8FAFC")
    height = fig.get_figheight()

    def label(x, inch, s, size=10, color=ink, bold=False, ha="left"):
        fig.text(
            x,
            1 - inch / height,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    label(0.045, 0.42, "Where a batch of 16 cosmologies spends time", 19, bold=True)
    label(
        0.045,
        0.82,
        f"ABCMB   /   {device}   /   12 held-out groups, synchronized warm evaluations   /   192 physical inputs",
        10,
        sub,
    )
    for x, t in (
        (0.045, "Stage"),
        (0.344, "Execution method"),
        (0.68, "Median time"),
        (0.82, "Paired speed ratio"),
        (0.934, "Wins"),
    ):
        label(x, 1.34, t, 9, ink, True, "left" if x < 0.6 else "right")
    for j, r in enumerate(records):
        y = 1.90 + 0.86 * j
        fig.add_artist(
            plt.Line2D(
                [0.045, 0.947],
                [1 - (y - 0.38) / height] * 2,
                lw=0.6,
                color="#CDD9E0",
                transform=fig.transFigure,
            )
        )
        label(0.045, y, r["group"], 9.7, ink, True)
        for dy, color, k in ((-0.14, a, "before"), (0.14, b, "after")):
            label(0.344, y + dy, r[k], 9.8, color)
            label(0.68, y + dy, f"{r[k + '_s'] * 1000:,.2f} ms", 10, color, True, "right")
        label(
            0.82,
            y - 0.13,
            f"{r['paired_median']:.2f}×",
            12,
            b if r["paired_median"] > 1 else a,
            True,
            "right",
        )
        label(0.82, y + 0.15, f"[{r['lo']:.2f}, {r['hi']:.2f}]", 8.5, sub, False, "right")
        label(0.934, y, f"{r['faster']} / {r['groups']}", 10, ink, True, "right")
    label(
        0.045,
        height - 0.98,
        "Speed ratio = first time / second time in each group. Values above one favor the second method. Wins count faster groups for that method.",
        9,
        sub,
    )
    label(
        0.045,
        height - 0.68,
        "Brackets give 95% group-resampling intervals. Jobs used separate allocations. Repeated measurements within a group are averaged first.",
        9,
        sub,
    )
    label(
        0.045,
        height - 0.38,
        "The stages overlap or cover different operations. Use the complete chain timings for throughput. Device refers to GPU execution of the measured stage.",
        9,
        sub,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(path / ("device-stages." + suffix), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    device, rows = summarize(args.folder)
    output = args.output or args.folder
    output.mkdir(parents=True, exist_ok=True)
    with (output / "device-stages.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(output, device, rows)
