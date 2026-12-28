"""Render the same-T4 comparison and matching Planck score residuals."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
m = json.loads((HERE / "measurements.json").read_text())
a, d = m["paired_abcmb"], m["disco"]


def rows(source, *keys):
    return [sum(e[k] for k in keys) for e in source["warm"]]


abc = np.array([rows(a, "background_s", "pe_s"), rows(a, "cls_s"), rows(a, "total_s")])
ref = np.array([rows(d, "ode_s"), rows(d, "projection_s"), rows(d, "fused_s")])
navy, green, orange, gray = "#163255", "#007965", "#b45026", "#536880"
plt.rcParams.update({"font.size": 10, "text.color": navy, "axes.labelcolor": gray,
                     "xtick.color": gray, "ytick.color": navy, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.spines.bottom": False, "axes.titleweight": "bold"})
fig, (left, right) = plt.subplots(1, 2, figsize=(12.3, 4.9), gridspec_kw={"width_ratios": [1.12, 1]})
fig.subplots_adjust(left=.152, right=.975, top=.76, bottom=.24, wspace=.32)
fig.text(.036, .909, "Two cosmologies on one Tesla T4", size=19, weight="bold")
fig.text(.036, .846, "Lensed spectra through 2,508   /   Four warm batches   /   No gradient or likelihood in the timings", color=gray)
y = np.array([2, 1, 0])
left.set_xscale("log")
left.set_xlim(.004, 48)
left.grid(axis="x", color="#dee5ec")
left.set_axisbelow(True)
for values, name, offset, color in [(abc, "ABCMB", .15, navy), (ref, "DISCO", -.15, green)]:
    for i, row in enumerate(values):
        cy = y[i] + offset
        left.hlines(cy, row.min(), row.max(), lw=2, color=color)
        left.plot(row.mean(), cy, "o", color=color, ms=7, label=name if i == 0 else None)
        left.text(1.24 * row.max(), cy, f"{row.mean():.3g}", va="center", color=color, weight="bold")
left.set_ylim(-.55, 2.55)
left.set_yticks(y, ["Background and\nperturbations", "Projection\nand lensing", "End to end"])
left.tick_params(axis="y", length=0, pad=9)
left.set_xticks([.01, .1, 1, 10], ["0.01", "0.1", "1", "10"])
left.set_xlabel("Wall time per pair (s, log scale)")
left.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, .97))
delta = np.array(m["modes"]["disco"]["planck_delta"])
right.set_title("Planck log likelihood difference", loc="left", pad=12)
right.axhline(0, color=gray, lw=.9)
right.grid(axis="y", color="#dee5ec")
right.set_axisbelow(True)
right.bar(np.arange(1, 11), delta, color=np.where(delta < 0, orange, green), width=.68)
right.set_xticks(range(1, 11))
right.set_ylim(-2.33, 1.13)
right.set_xlabel("Matched input index")
right.set_ylabel("DISCO minus ABCMB")
fig.text(.036, .064, "Points show means and lines show ranges. DISCO end-to-end timing uses one fused call. Each score uses the same full Planck data.",
         size=9.4, color=gray)
fig.savefig(HERE / "forward.png", dpi=155)
