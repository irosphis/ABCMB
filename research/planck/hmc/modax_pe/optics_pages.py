"""Sampler and reference-resolution pages for the paired T4 study."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from .residual_record import PARAMETERS, read

INK = "#132F44"
MUTED = "#506679"
COOL = "#1C5878"
TEAL = "#058377"
RUST = "#B85A27"
FAINT = "#DAE6EB"
LABELS = ("Full-angle control", "Banded, 200 modes", "Weighted, 164 modes")
PARAMS = (r"$\omega_b$", r"$\omega_c$", r"$h$", r"$\tau$", r"$\ln(10^{10}A_s)$", r"$n_s$")


def text(fig, x, y, s, *, size=10, color=INK, bold=False, align="left"):
    fig.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        color=color,
        fontsize=size,
        weight="bold" if bold else "normal",
    )


def line(fig, y):
    fig.add_artist(Rectangle((0.05, y), 0.9, 0.0014, transform=fig.transFigure, color=FAINT, lw=0))


def begin(title, caption):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(11.15, 8.50), facecolor="white")
    text(fig, 0.05, 0.946, title, size=19, bold=True)
    text(fig, 0.05, 0.897, caption, size=11, color=MUTED)
    line(fig, 0.861)
    return fig


def save(fig, dest):
    for suffix in (".png", ".pdf"):
        fig.savefig(dest.with_suffix(suffix), facecolor="white", dpi=180)
    plt.close(fig)


def costs(runs, dest):
    if len(runs) != 3 or runs[-1]["evolution_profile"]["name"] != "weighted164":
        raise ValueError("Require the frame, banded and weighted 164-mode runs")
    if any(d["device"] != "Tesla T4" or d["attempts"] != 12288 for d in runs):
        raise ValueError("This figure requires matched full T4 trajectories")
    fig = begin(
        "ABCMB    /    Planck 2018 on a Tesla T4",
        "Flat ΛCDM    •    Plik TTTEEE + Commander TT + SimAll EE    •    6 cosmological and 21 nuisance parameters",
    )
    text(fig, 0.05, 0.813, "Time through the last forward block", size=13, bold=True)
    text(
        fig,
        0.05,
        0.771,
        "Seconds on three separate T4 allocations. Each run uses 32 chains and 384 rounds with the same pilot and seed.",
        color=MUTED,
    )
    limit = max(r["forward_s"] for r in runs)
    for i, (r, label) in enumerate(zip(runs, LABELS, strict=True)):
        y = 0.706 - 0.064 * i
        text(fig, 0.05, y, label, size=10)
        start = 0.267
        for duration, color in [(r["forward_s"] - r["active_s"], COOL), (r["active_s"], TEAL)]:
            size = 0.592 * duration / limit
            fig.add_artist(
                Rectangle(
                    (start, y - 0.0205), size, 0.041, transform=fig.transFigure, color=color, lw=0
                )
            )
            text(
                fig,
                start + size * 0.5,
                y,
                f"{duration:.1f}",
                color="white",
                bold=True,
                align="center",
            )
            start += size
        text(fig, start + 0.01, y, f"{r['forward_s']:,.1f} s", bold=True)
    text(fig, 0.267, 0.521, "■  Setup, compilation and other overhead", color=COOL, size=9.7)
    text(fig, 0.623, 0.521, "■  Forward sampling blocks", color=TEAL, size=9.7)
    text(fig, 0.05, 0.459, "Sampling efficiency", size=13, bold=True)
    cols = (0.05, 0.34, 0.433, 0.53, 0.626, 0.733, 0.835, 0.948)
    labels = (
        "Schedule",
        "s / round",
        "Accept",
        r"Max $\hat R$",
        "Min bulk",
        "Min tail",
        "Bulk / s",
        "MiB",
    )
    for i, t in enumerate(labels):
        text(
            fig,
            cols[i],
            0.408,
            t,
            color=MUTED,
            size=9.7,
            bold=True,
            align="left" if not i else "right",
        )
    line(fig, 0.386)
    for n, r in enumerate(runs):
        d = r["joint"]
        fields = (
            LABELS[n],
            f"{r['warm_round_s']:.3f}",
            f"{r['acceptances'] / r['attempts']:.1%}",
            f"{d['max_rhat']:.4f}",
            f"{d['min_ess_bulk']:,.0f}",
            f"{d['min_ess_tail']:,.0f}",
            f"{r['min_joint_bulk_per_wall_s']:.2f}",
            f"{r['sampled_peak_MiB']:,.0f}",
        )
        for i, v in enumerate(fields):
            text(
                fig,
                cols[i],
                0.353 - 0.052 * n,
                v,
                size=10,
                color=TEAL if n == 2 else INK,
                bold=n == 2,
                align="left" if not i else "right",
            )
    line(fig, 0.215)
    msg = (
        "A round includes 32 new physical proposals and conditional foreground updates. The step time is the warm block median.",
        "All diagnostics use 288 retained draws per chain. Bulk / s is the smallest bulk ESS across 27 coordinates divided by forward wall time.",
        "Setup uses an existing 16-position response bank and CUDA images. Building them separately took 421.17 and 176.22 seconds.",
        "Peak GPU memory comes from device sampling. Timers exclude installation, transfers to Colab, the reverse audit and CPU reference work.",
        "The split HMC proposal uses a frozen physical response. Each decision uses a new lensed spectrum, raw lowE, priors and Jacobians.",
    )
    for i, t in enumerate(msg):
        text(fig, 0.05, 0.173 - i * 0.032, t, color=MUTED, size=9.1)
    save(fig, dest)


def attribution(runs, paired, dest):
    r = runs[-1]
    shifts = paired["comparisons"]
    if r["evolution_profile"]["name"] != "weighted164" or paired["positions"] != 1152:
        raise ValueError("Mismatched endpoint or comparison")
    fig = begin(
        "How much does the CLASS resolution matter?",
        "Marginal means    •    Positive values indicate a higher CLASS mean    •    Bars show one Monte Carlo standard error",
    )
    text(
        fig,
        0.05,
        0.81,
        "The same physical inputs isolate numerical differences",
        size=13,
        bold=True,
    )
    text(
        fig,
        0.05,
        0.765,
        "The two paired estimates use all 1,152 held-out positions. The independent comparison uses the retained draws from both samplers.",
        color=MUTED,
        size=9.9,
    )
    data = []
    for name in PARAMETERS:
        c = r["class_contrast"][name]
        sd = r["parameters"][name]["sd"]
        pooled_width = np.hypot(sd, sd / c["sd_ratio"]) / np.sqrt(2)
        vals = [(-c["posterior_sd_units"], c["pooled_mcse"] / pooled_width)]
        for label in ("base", "tight"):
            p = shifts["weighted164_to_" + label]["shifts"][name]
            vals.append((p["shift_in_sd"], p["mcse_in_sd"]))
        data.append(vals)
    a = np.array(data)
    ax = fig.add_axes([0.143, 0.284, 0.434, 0.373])
    ax.set_yticks(range(6), PARAMS)
    ax.set_ylim(5.6, -0.6)
    xmax = max(0.12, float(np.max(np.abs(a[:, :, 0]) + a[:, :, 1])) + 0.012)
    ax.set_xlim(-xmax, xmax)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=8, color=MUTED, labelcolor=INK)
    ax.grid(axis="x", color=FAINT, lw=0.8)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("CLASS minus ABCMB   (posterior standard deviations)", labelpad=10, color=MUTED)
    colors = (COOL, RUST, TEAL)
    markers = ("o", "s", "D")
    captions = ("Independent chains", "Paired, original CLASS", "Paired, tight CLASS")
    for j, (c, m) in enumerate(zip(colors, markers, strict=True)):
        ax.errorbar(
            a[:, j, 0],
            np.arange(6) + (j - 1) * 0.227,
            xerr=a[:, j, 1],
            fmt=m,
            color=c,
            markersize=4.5,
            elinewidth=1.4,
            capsize=2,
        )
    fig.legend(
        handles=[
            Line2D([], [], marker=m, label=l, color=c, ls="", markersize=6)
            for m, l, c in zip(markers, captions, colors, strict=True)
        ],
        loc="center",
        bbox_to_anchor=(0.49, 0.71),
        ncol=3,
        frameon=False,
        fontsize=10,
        labelcolor=INK,
        columnspacing=4,
    )
    for j, (key, c) in enumerate(zip(("Chains", "Original", "Tight"), colors, strict=True)):
        x = 0.71 + 0.113 * j
        text(fig, x, 0.65, key, size=10, bold=True, align="right", color=c)
        for i in range(6):
            y = 0.284 + 0.373 * (5.6 - i) / 6.2
            text(fig, x, y, f"{a[i, j, 0]:+.4f}", size=11, align="right", color=c)
    line(fig, 0.179)
    text(
        fig,
        0.05,
        0.14,
        "The original CLASS chain and the tighter replay use the same physics and priors. Tightening changes hierarchy lengths and integration grids.",
        size=9.2,
        color=MUTED,
    )
    text(
        fig,
        0.05,
        0.102,
        "The independent residual uses the RMS of the two posterior widths. Both paired residuals use the width of the shared importance sample.",
        size=9.2,
        color=MUTED,
    )
    text(
        fig,
        0.05,
        0.064,
        "Tight CLASS supplies scores on saved points. Its column is a reweighting estimate. The CPU sampler itself used the original precision.",
        size=9.2,
        color=MUTED,
    )
    save(fig, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("chains", type=Path)
    p.add_argument("comparison", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    chain = read(a.chains)
    costs(chain, a.output / "costs")
    attribution(chain, read(a.comparison), a.output / "attribution")
