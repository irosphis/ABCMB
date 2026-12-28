"""Render synchronized pair times and CLASS-referenced Planck differences."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--chord", action="store_true")
chord = parser.parse_args().chord
stem = "chord" if chord else "combined"
m = json.loads((HERE / f"{stem}.json").read_text())
navy, green, blue, amber, gray = "#13324c", "#008472", "#4378b2", "#c16826", "#576c7c"
plt.rcParams.update({"font.size": 10, "text.color": navy, "axes.labelcolor": gray,
                     "xtick.color": gray, "ytick.color": navy, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.spines.bottom": False, "axes.titleweight": "bold"})
fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.35), gridspec_kw={"width_ratios": [1.2, 1]})
fig.subplots_adjust(left=.143, right=.964, top=.718, bottom=.24, wspace=.26)
fig.text(.038, .896, "ABCMB and DISCO on one Tesla T4", size=19, weight="bold")
fig.text(.038, .838, "Lensed spectra through ℓ = 2,508   /   Batch size 2   /   Full Planck 2018 TT, TE, EE rescored on CPU",
         color=gray)
names = ("cyclic", "shared_native", "colored_native", "shared", "colored", "disco")
labels = ("ABCMB control", "Shared, native", "Colored, native", "Shared, cache", "Colored, cache", "DISCO fused")
if chord:
    names = ("cyclic", "host_native", "host_fp32_native", "host", "host_fp32", "disco")
    labels = ("ABCMB control", "FP64, native", "FP32, native", "FP64, cache", "FP32, cache", "DISCO fused")
y = np.arange(len(names))[::-1]
left.set_yticks(y, labels)
left.set_ylim(-.55, 5.55)
left.set_axisbelow(True)
left.grid(axis="x", color="#e3eaef")
left.tick_params(axis="both", length=0)
left.set_title("Forward seconds per pair", loc="left", pad=12, color=navy)
left.set_xlim(0, max(s.get("total_s", 0) for s in m["timings"].values())*1.22)
for i, name in enumerate(names):
    s = m["timings"][name]
    if name == "disco":
        elapsed = s["fused_s"]
        left.barh(y[i], elapsed, color=navy, height=.54)
    else:
        elapsed = 0.
        for key, label, color in (("background_s", "Background", blue), ("pe_s", "Perturbations", green),
                                  ("projection_s", "Spectra", amber)):
            left.barh(y[i], s[key], height=.54, left=elapsed, color=color, label=label if i == 0 else None)
            elapsed += s[key]
    left.text(elapsed+.24, y[i], f"{elapsed:.3f}" if elapsed < 1 else f"{elapsed:.2f}", va="center", weight="bold")
left.legend(loc="upper left", bbox_to_anchor=(-.03, -.098), ncol=3, frameon=False, fontsize=9,
            handlelength=1.15, columnspacing=1.1)
right.axhline(0, lw=1, color="#9badb9")
right.set_title("Planck log likelihood minus tight CLASS", loc="left", pad=12, color=navy)
right.set_xticks(range(1, 11))
right.set_xlim(.6, 10.4)
right.grid(axis="y", color="#e3eaef")
right.tick_params(axis="both", length=0)
trial = ("host_fp32", "FP32, cache") if chord else ("colored", "Colored, cache")
for name, label, color, symbol in (("disco", "DISCO", navy, "s"), (*trial, amber, "o"),
                                   ("cyclic", "ABCMB control", green, "+")):
    row = next(e for e in m["errors"] if e["first"] == name and e["second"] == "tight")
    right.plot(range(1, 11), row["planck_delta"], color=color, label=label,
               linestyle="none", marker=symbol, ms=7 if symbol == "+" else 5,
               mfc="none" if symbol == "o" else color, mew=1.4)
right.legend(loc="upper left", bbox_to_anchor=(-.045, -.098), frameon=False, ncol=3,
             fontsize=9, handlelength=1., columnspacing=1.0)
fig.text(.038, .047, "Times average four warm pairs. Points 1–10 include the first pair. Models use different grids and numerical approximations.",
         color=gray, size=9.5)
fig.savefig(HERE / f"{stem}.png", dpi=155)
