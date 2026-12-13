"""Build the figure from the paired T4 measurements and the L4 profile."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parent
paired = json.loads((root / "paired.json").read_text())
trace = json.loads((root / "traffic.json").read_text())
assert paired["paired_saves"] and paired["device"] == "Tesla T4"
assert trace["slab"]["device"] == "NVIDIA L4"
ink, muted, grey = "#102e42", "#49677d", "#d8e4eb"
teal, blue = "#00756b", "#386592"
fig = plt.figure(figsize=(11.7, 6.65), facecolor="white")


def text(x, y, message, size=11, color=ink, weight="normal"):
    fig.text(x, y, message, color=color, fontsize=size, weight=weight, va="center")


def bars(y, h, limit, n):
    ax = fig.add_axes([0.207, y, 0.68, h])
    ax.set_axis_off()
    ax.set_xlim(0, limit)
    ax.set_ylim(n - 0.5, -0.5)
    return ax


text(0.05, 0.929, "Where ABCMB spends time on perturbation derivatives", 19, weight="bold")
text(0.05, 0.864, "Planck 2018   /   Plik TTTEEE + Commander TT + SimAll EE   /   Two chains   /   FP64", color=muted)
text(0.05, 0.763, "T4    Time per two-chain gradient evaluation", 14, weight="bold")
text(0.05, 0.705, "Four matched batches after compilation. Both paths use the same implicit derivative and all 601 modes.", color=muted)
old, new = [paired["times"][k] for k in ("reference", "g")]
ax = bars(0.448, 0.218, 1.05 * max(old["mean"], new["mean"]), 2)
for i, (row, color, name) in enumerate(((old, blue, "Standard saves"), (new, teal, "Indexed saves"))):
    t, pe = row["mean"], row["per_stage"]["pe"]
    ax.barh(i, pe, color=color, height=0.66)
    ax.barh(i, t - pe, left=pe, color=grey, height=0.66)
    ax.text(-0.025 * old["mean"], i, name, ha="right", va="center", fontsize=11, color=ink)
    ax.text(0.017 * old["mean"], i, f"Perturbations   {pe:.2f} s", va="center", fontsize=11, color="white")
    ax.text(t + 0.013 * old["mean"], i, f"{t:.2f} s", va="center", color=ink, fontsize=12, weight="bold")
text(0.05, 0.408, "Light grey includes background evolution, spectra, lensing, likelihoods and the gradient contraction.", 10.5, muted)
text(0.05, 0.313, "L4    GPU event time in the original perturbation calculation", 14, weight="bold")
text(0.05, 0.257, "Separate profile of the first 101 modes. Each full-history transpose ran 1,090 times.", color=muted)
ax = bars(0.098, 0.121, trace["summed_event_s"], 1)
frac = trace["fraction_of_summed_events"]
ax.text(-0.025 * trace["summed_event_s"], 0, "Standard saves", ha="right", va="center", fontsize=11, color=ink)
ax.barh(0, trace["transpose_s"], color=blue, height=0.61)
ax.barh(0, trace["summed_event_s"] - trace["transpose_s"], left=trace["transpose_s"], color=grey, height=0.61)
ax.text(0.018, 0.5, f"Two transposes    {frac:.2%}", transform=ax.transAxes, va="center", color="white", fontsize=11)
ax.text(frac + 0.018, 0.5, f"Other events    {1-frac:.2%}", transform=ax.transAxes, va="center", color=ink, fontsize=11)
text(0.05, 0.055, "The L4 share uses summed GPU activity durations. Only the T4 comparison measures the change in total time.", 10.5, muted)
fig.savefig(root / "timing.png", dpi=144)
