"""Plot synchronized wall times and centered paired log-likelihood residuals."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter


def plot(data, destination):
    if data["positions"] != 1152 or data["device"] != "Tesla T4":
        raise ValueError("Expected the paired 1152-position T4 experiment")
    a, b, *ctrl = data["runs"]
    methods = [
        ("Full-angle control, 200 modes", a["methods"]["time224"]),
        ("Small-angle lens", a["methods"]["angle32"]),
        ("Sparse potential", a["methods"]["sparse"]),
        ("Local matter interpolation", a["methods"]["local"]),
        ("Compact projection", b["methods"]["uniform"]),
        ("Banded projection", b["methods"]["band"]),
    ]
    if ctrl:
        control = ctrl[0]["methods"]
        methods.extend(
            [
                (label, control[key])
                for key, label in (
                    ("prefix", "Adaptive onset (rejected)"),
                    ("weighted", "Banded + source weights"),
                    ("adaptive", "Both changes (rejected)"),
                )
            ]
        )
    if len(ctrl) > 1:
        wave = ctrl[1]["methods"]
        methods.extend(
            [
                ("Banded, 164 modes", wave["nominal164"]),
                ("164 modes + source weights", wave["weighted164"]),
            ]
        )
    d = data["reference"]
    methods.append(("DISCO-CMB reference¹", dict(d["cost"], vs_class=d["vs_class"])))
    fg, muted, blue, teal, orange = "#132F44", "#506679", "#1C5878", "#088886", "#B85A27"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(11.15, 4.15 + 0.39 * len(methods)), facecolor="white")
    fig.text(
        0.024,
        0.948,
        "ABCMB   /   CMB projection and evolution",
        fontsize=18,
        color=fg,
        weight="bold",
    )
    fig.text(
        0.025,
        0.901,
        "Planck 2018 TTTEEE + low-ℓ TT, EE     •     1,152 matched positions     •     NVIDIA Tesla T4",
        color=muted,
        fontsize=10.3,
    )
    left = fig.add_axes([0.249, 0.245, 0.408, 0.495])
    right = fig.add_axes([0.725, 0.245, 0.236, 0.495])
    left.set_title(
        "Device time per 16 positions", loc="left", color=fg, fontweight="bold", fontsize=11, pad=17
    )
    right.set_title(
        "Score gap to tight CLASS", loc="left", color=fg, fontweight="bold", fontsize=11, pad=17
    )
    left.legend(
        handles=[
            Patch(color=blue, label="Perturbations"),
            Patch(color=teal, label="Projection + score"),
        ],
        loc="lower left",
        frameon=False,
        fontsize=9,
        ncol=2,
        bbox_to_anchor=(-0.02, 1.098),
        labelcolor=muted,
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, labelcolor=muted, pad=6, labelsize=9.2)
        ax.set_ylim(len(methods) - 0.55, -0.53)
        ax.grid(axis="x", lw=0.7, color="#DFE7EA")
        ax.set_axisbelow(True)
        ax.axhline(len(methods) - 1.52, color="#CCD6DE", lw=1)
    left.set_yticks(range(len(methods)), [m[0] for m in methods], color=fg, fontsize=9.6)
    right.set_yticks([])
    left.set_xlim(0, max(720.0, max(m[1]["total_s"] for m in methods) * 1130.0))
    left.set_xlabel("Warm mean  (ms)", color=muted, labelpad=9, fontsize=9.2)
    right.set_xscale("log")
    right.set_xlim(0.025, max(2.0, max(m[1]["vs_class"]["centered_rms"] for m in methods) * 2.1))
    right.set_xticks([0.03, 0.1, 0.3, 1.0])
    right.xaxis.set_major_formatter(ScalarFormatter())
    right.tick_params(which="minor", length=0)
    right.set_xlabel(
        "Centered RMS of Δ log likelihood  (log scale)", color=muted, labelpad=9, fontsize=8.9
    )
    for i, (_, m) in enumerate(methods):
        t1, t2 = m["ode_s"] * 1000, m["projection_with_score_s"] * 1000
        left.barh(i, t1, color=blue, height=0.48)
        left.barh(i, t2, color=teal, height=0.48, left=t1)
        for t, pos in ((t1, t1 / 2), (t2, t1 + t2 / 2)):
            if t > 45:
                left.text(pos, i, f"{t:.0f}", va="center", ha="center", color="white", fontsize=8.5)
        left.text(
            t1 + t2 + 10, i, f"{t1 + t2:.1f}", va="center", color=fg, fontsize=9.2, weight="bold"
        )
        err = m["vs_class"]["centered_rms"]
        right.scatter(err, i, color=orange, s=32, zorder=2)
        right.text(err * 1.13, i, f"{err:.3f}", color=fg, va="center", fontsize=9)
    fig.text(
        0.026,
        0.107,
        "Each mean covers 60 groups after 12 warm-up groups. Timing excludes CPU preparation, compilation and MCMC.",
        color=muted,
        fontsize=9.1,
    )
    fig.text(
        0.026,
        0.069,
        "¹ DISCO receives the reionization midpoint. Physics, save grids and stage boundaries differ. Separate runs used the same model of GPU.",
        color=muted,
        fontsize=8.8,
    )
    fig.text(
        0.026,
        0.032,
        "All scores include Plik TTTEEE, Commander TT and tabulated SimAll EE. Lensing reconstruction is off.",
        color=muted,
        fontsize=8.8,
    )
    for ext in ("pdf", "png"):
        fig.savefig(destination.with_suffix("." + ext), dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.data.read_text()), args.destination)
