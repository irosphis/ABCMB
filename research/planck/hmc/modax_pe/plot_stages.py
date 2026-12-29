"""Draw the matched wall-time breakdown, with a separate horizontal scale for each workload."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from .attribution import STAGES

INK = "#102b40"
SOFT = "#496276"
PALETTE = ("#6e8597", "#066b77", "#e19a43", "#b9584a", "#b5c4cf")
LABELS = ("Visible input cost", "Evolution", "Projection", "Score", "Other")


def figure(report, dest):
    arms = [
        ("disco", "DISCO  /  FP32"),
        ("double_full", "ABCMB  /  FP64"),
        ("double_mixed", "FP64  +  mixed optics"),
        ("double_linear", "FP64  +  factored optics"),
        ("double_overlap", "FP64  +  shared pipeline"),
        ("single_mixed", "FP32  +  mixed optics"),
        ("single_linear", "FP32  +  factored optics"),
        ("single_overlap", "FP32  +  shared pipeline"),
    ]
    costs = report["modes"]
    arms = [a for a in arms if all(a[0] in k["cost"] for k in costs.values())]
    if len(arms) < 2 or not report["batches"]:
        raise ValueError("Incomplete stage comparison")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": SOFT,
            "ytick.color": INK,
        }
    )
    fig = plt.figure(figsize=(11, 10.1))
    fig.text(0.056, 0.948, "Where the time goes", fontsize=23, weight="bold")
    fig.text(
        0.953,
        0.954,
        report["device"].upper() + "   /   BATCH 8",
        color=PALETTE[1],
        ha="right",
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.056,
        0.913,
        "Planck 2018   /   Full Plik TTTEEE, Commander TT, raw SimAll EE and priors    •    Lensed spectra",
        color=SOFT,
        fontsize=11,
    )
    handles = [Patch(facecolor=c, label=tag) for c, tag in zip(PALETTE, LABELS, strict=True)]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.046, 0.868),
        ncol=5,
        frameon=False,
        columnspacing=2.4,
        handlelength=1.7,
    )
    for kind, name, y in [
        ("value", "A   /   One score at each position", 0.536),
        ("dual", "B   /   Score and physical derivatives", 0.176),
    ]:
        rec = costs[kind]["cost"]
        ax = fig.add_axes([0.288, y, 0.489, 0.259])
        ax.spines[:].set_visible(False)
        fig.text(0.056, y + 0.278, name, fontsize=13, weight="bold")
        fig.text(0.848, y + 0.278, "Batch, s", fontsize=10, ha="right", color=SOFT, weight="bold")
        fig.text(0.952, y + 0.278, "vs DISCO", fontsize=10, ha="right", color=SOFT, weight="bold")
        times = [rec[k]["total_s"] for k, _ in arms]
        pos = np.arange(len(arms))
        stage = np.array([[rec[k]["means_s"][j] for k, _ in arms] for j in STAGES])
        np.testing.assert_allclose(stage.sum(axis=0), times)
        left = np.zeros(len(arms))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dae4e9", lw=0.7)
        for x, color in zip(stage, PALETTE, strict=True):
            ax.barh(pos, x, left=left, height=0.59, color=color)
            left += x
        ax.set_xlim(0, max(times) * 1.035)
        ax.set_ylim(len(arms) - 0.5, -0.5)
        ax.set_yticks(pos, [s for _, s in arms])
        ax.tick_params(length=0, pad=7)
        ax.tick_params(axis="x", labelsize=9)
        for i, t in enumerate(times):
            ax.text(
                1.145,
                i,
                f"{t:.3f}",
                va="center",
                ha="right",
                transform=ax.get_yaxis_transform(),
                color=INK,
            )
            ax.text(
                1.358,
                i,
                f"{t / times[0]:.2f}×" if i else "1.00×",
                va="center",
                ha="right",
                transform=ax.get_yaxis_transform(),
                color=PALETTE[1],
                weight="bold",
            )
    n = report["batches"]
    fig.text(
        0.056,
        0.108,
        f"Warm means for {n} identical batches of eight positions. Ratios use seconds per batch. The two axes have different scales.",
        color=SOFT,
        fontsize=10,
    )
    fig.text(
        0.056,
        0.084,
        "DISCO includes background in evolution and receives the reionization redshift and its derivative from ABCMB.",
        color=SOFT,
        fontsize=10,
    )
    footer = "The physical models and quadratures differ. These are score timings, not effective sampling speeds."
    if "single_overlap" in rec:
        footer = "Shared pipeline on a separate T4. Only exposed CPU time is counted. Different models and quadratures remain."
    fig.text(0.056, 0.060, footer, color=SOFT, fontsize=10)
    for ext in (".png", ".pdf"):
        fig.savefig(dest.with_suffix(ext), dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    figure(json.loads(a.report.read_text()), a.dest)
