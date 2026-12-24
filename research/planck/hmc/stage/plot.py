"""Render the stage timings and the variation of matched log likelihood errors."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
INK, GREY, LIGHT = "#102e42", "#465e73", "#dce6ec"
BLUE, TEAL, ORANGE, PLUM = "#3265a1", "#007968", "#b65115", "#824179"


def main():
    rows = json.loads((ROOT / "measurements.json").read_text())
    fig = plt.figure(figsize=(11.4, 8.1), facecolor="white")

    def title(x, y, msg, size=11, color=INK, weight="normal"):
        fig.text(x, y, msg, fontsize=size, color=color, weight=weight, va="center")

    title(.055, .947, "ABCMB solver changes on one Tesla T4", 21, weight="bold")
    title(.055, .895, "Planck 2018 TTTEEE + low-ℓ TT and EE    /    Two chains    /    One 0.06 eV neutrino    /    FP64", 11, GREY)
    title(.055, .817, "Warm gradient time for two cosmologies", 14, weight="bold")
    title(.055, .771, "Colour shows perturbations. Grey shows other stages. Dots mark four matched batches per variant.", 10.5, GREY)
    labels = [("baseline", "Original sparse", BLUE), ("joint", "Joint factors", BLUE),
              ("cyclic", "Cyclic reduction", TEAL), ("nested", "Nested · 234 modes", ORANGE),
              ("shift", "Shifted · 200 modes", PLUM)]
    bar = fig.add_axes([.255, .477, .62, .258])
    bar.set_axis_off()
    top = max(max(row["timings"]["batch_seconds"]) for row in rows.values())
    bar.set_xlim(0, top*1.02)
    bar.set_ylim(4.5, -.5)
    for y, (name, label, color) in enumerate(labels):
        timing = rows[name]["timings"]
        pe, full = timing["stage_means"]["pe"], timing["batch_mean"]
        bar.barh(y, pe, color=color, height=.66)
        bar.barh(y, full-pe, left=pe, color=LIGHT, height=.66)
        bar.scatter(timing["batch_seconds"], y + np.linspace(-.18, .18, 4), color=INK,
                    edgecolors="white", s=25, linewidth=.6, zorder=5)
        bar.text(-.024*top, y, label, color=INK, ha="right", va="center", fontsize=10.8)
        bar.text(top*1.04, y, f"{full:.2f} s", fontsize=11, va="center", color=INK, weight="bold")
    title(.055, .416, "Grid error after removing each grid’s mean log likelihood offset", 14, weight="bold")
    title(.055, .37, "Differences from a 601-mode calculation at ten identical inputs. Points are separate evaluations.", 10.5, GREY)
    ax = fig.add_axes([.118, .127, .80, .214])
    ax.axhline(0, color=GREY, linewidth=.9)
    ax.grid(axis="y", color=LIGHT, linewidth=.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=GREY)
    legend = []
    for (name, label, color), dx, mark in zip([labels[0], *labels[3:]], [-.19, 0., .19], ["o", "s", "D"]):
        val = np.asarray(rows[name]["against_dense"]["delta_log_likelihood"])
        ax.scatter(np.arange(len(val)) + dx, val - val.mean(), s=42, marker=mark, color=color,
                   edgecolors="white", linewidth=.7, zorder=6)
        legend.append(Line2D([], [], marker=mark, linestyle="none", color=color, label=label))
    ax.set_xticks(range(10), ["Seed A", "Seed B"] + [f"Point {i+1}" for i in range(8)])
    ax.set_xlim(-.53, 9.53)
    ax.margins(y=.16)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.51,.023),
               frameon=False, ncols=3, fontsize=10.5, handletextpad=.32, labelcolor=INK)
    fig.savefig(ROOT / "comparison.png", dpi=135)


if __name__ == "__main__":
    main()
