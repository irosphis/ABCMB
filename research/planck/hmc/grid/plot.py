"""Render measured time per point and fixed-coordinate Planck differences."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def main():
    root = Path(__file__).resolve().parent
    report = json.loads((root / "measured.json").read_text())
    costs = report["timings"]
    diffs = report["comparison"]
    ink, muted, grey = "#102e42", "#476478", "#d9e5eb"
    teal, blue, orange = "#007667", "#386492", "#ba581b"
    fig = plt.figure(figsize=(11.9, 7.6), facecolor="white")

    def text(x, y, msg, size=11, color=ink, weight="normal"):
        fig.text(x, y, msg, fontsize=size, color=color, weight=weight, va="center")

    text(.045, .94, "ABCMB gradient throughput on one Tesla T4", 20, weight="bold")
    text(.045, .886, "Full Planck 2018 TTTEEE + low-ℓ TT and EE    /    One 0.06 eV neutrino    /    FP64", color=muted)
    text(.045, .807, "Warm time per cosmology", 14, weight="bold")
    text(.046, .758, "Eight identical substep positions per row. Coloured bars show perturbations. Grey includes all other stages.", 11, muted)
    ax = fig.add_axes([.246, .476, .62, .255])
    ax.set_axis_off()
    order = [("control", "Original dense  ·  2"), ("dense", "Updated dense  ·  2"),
             ("sparse", "Sparse  ·  2"), ("batch4", "Sparse  ·  4"), ("batch8", "Sparse  ·  8")]
    order = [(k, label) for k, label in order if k in costs]
    top = max(costs[k]["per_point"] for k, _ in order)
    ax.set_xlim(0, 1.015 * top)
    ax.set_ylim(len(order) - .5, -.5)
    for i, (k, label) in enumerate(order):
        sec = costs[k]["per_point"]
        pe = costs[k]["stage_means"]["pe"] / costs[k]["chains"]
        ax.barh(i, pe, color=blue if k in ("control", "dense") else teal, height=.71)
        ax.barh(i, sec - pe, left=pe, color=grey, height=.71)
        ax.text(-.023 * top, i, label, va="center", ha="right", color=ink, fontsize=11)
        ax.text(sec + .018 * top, i, f"{sec:.2f} s", va="center", color=ink, weight="bold", fontsize=11)
    text(.045, .427, "Rows identify the grid and batch size. Warm throughput excludes compilation, proposals and disk writes.", 10.5, muted)
    text(.045, .347, "Planck log likelihood relative to the original dense calculation", 14, weight="bold")
    ax = fig.add_axes([.108, .105, .813, .187])
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", linewidth=.65, alpha=.20, color=muted)
    ax.axhline(0, linewidth=1, color=muted)
    ax.tick_params(length=0, labelsize=10, colors=muted)
    labels = []
    for name, desc, color, symbol in [("dense", "Updated dense", orange, "s"), ("sparse", "Sparse", teal, "o")]:
        if name not in costs:
            continue
        values = diffs[name + "_vs_control"]["planck_delta"]
        ids = np.arange(len(values))
        ax.scatter(ids, values, s=52, color=color, marker=symbol, edgecolors="white", zorder=5)
        labels.append(Line2D([], [], marker=symbol, color=color, linestyle="none", label=desc))
    ax.set_xticks(ids, ["Seed A", "Seed B"] + [f"Point {i + 1}" for i in range(8)])
    ax.set_xlim(-.42, len(ids) - .58)
    ax.margins(y=.2)
    ax.legend(handles=labels, frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1.05, .95),
              fontsize=10, handletextpad=.28, columnspacing=.75, labelcolor=ink)
    text(.045, .038, "The same physical inputs include rejected proposals. The points probe numerical changes near the initial state.", 10.5, muted)
    fig.savefig(root / "timing.png", dpi=144)


if __name__ == "__main__":
    main()
