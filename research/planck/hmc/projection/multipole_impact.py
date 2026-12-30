"""Plot the two independent tests of the primary multipole interpolation."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np


TAGS = ("moving", "quintic", "weighted")
CONTROLS = ("3-Cl", "5-Cl", "5-Dl")
LABELS = (r"Cubic $C_\ell$", r"Quintic $C_\ell$", r"Quintic $D_\ell$")
PARAMS = ("omega_b", "omega_c", "h", "tau", "ln1e10As", "ns")
PARAM_LABELS = (r"$\omega_b$", r"$\omega_c$", r"$H_0$", r"$\tau$", r"$\ln(10^{10}A_s)$", r"$n_s$")
COLORS = ("#334a69", "#04796e", "#c45329")


def numbers(cpu, gpu):
    if len(cpu["points"]) != 8 or len(cpu["nodes"]) != 130 or gpu["positions"] != 768:
        raise ValueError("Expected the paired 768 states and 8 unlensed reference skies")
    if set(gpu["multipole_maps"]) != set(TAGS):
        raise ValueError("Require all three matrices")
    refs = [gpu["comparisons"][k + "_to_tight"] for k in TAGS]
    for item in refs:
        for key in PARAMS:
            a, b = item["parameters"][key], refs[0]["parameters"][key]
            np.testing.assert_allclose(
                a["destination_mean"], b["destination_mean"], atol=1.0e-11, rtol=0
            )
    raw = [
        [cpu["spectra"][key]["output"][ch]["rms_normalized"] for ch in ("TT", "TE", "EE")]
        for key in CONTROLS
    ]
    lensed = [
        [gpu["spectra"][key + "_to_tight"][ch]["rms_fraction"] for ch in ("TT", "TE", "EE")]
        for key in TAGS
    ]
    return np.array(raw) * 1.0e6, np.array(lensed) * 1.0e6, refs


def draw(cpu, gpu, out):
    raw, lensed, refs = numbers(cpu, gpu)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "pdf.fonttype": 42,
            "text.color": "#1b293a",
            "axes.labelcolor": "#324761",
            "xtick.color": "#475c74",
            "ytick.color": "#475c74",
        }
    )
    fig = plt.figure(figsize=(11.2, 8.05), facecolor="#ffffff")
    fig.text(
        0.064,
        0.946,
        "CMB   /   PRIMARY POWER                                          ABCMB    +    PLANCK 2018",
        fontsize=10,
        color=COLORS[1],
        weight="bold",
    )
    fig.text(
        0.064, 0.884, "How much does the sparse interpolation matter?", fontsize=21, weight="bold"
    )
    fig.text(
        0.064,
        0.846,
        "All three layouts evaluate 130 primary multipoles. Each uses the same dense angular grid.",
        fontsize=11,
        color="#53677d",
    )
    handles = []
    for i, (name, data, caption) in enumerate(
        (
            ("Unlensed interpolation", raw, "8 CLASS spectra, omitted nodes through 2508"),
            ("Lensed residuals vs CLASS", lensed, "768 matched ABCMB positions, ℓ = 2–2508"),
        )
    ):
        left = 0.074 + 0.47 * i
        ax = fig.add_axes([left, 0.553, 0.384, 0.168])
        fig.text(left, 0.789, name, fontsize=13, weight="bold")
        fig.text(left, 0.757, caption, fontsize=9.5, color="#526986")
        for j, row in enumerate(data):
            bar = ax.bar(np.arange(3) + 0.23 * (j - 1), row, width=0.205, color=COLORS[j])
            if not i:
                handles.append(bar[0])
            for rect, v in zip(bar, row, strict=True):
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    v * 1.085,
                    f"{v:.0f}",
                    ha="center",
                    fontsize=9,
                )
        ax.set_ylim(0, max(data.flat) * 1.29)
        ax.set_xticks(range(3), ["TT", "TE", "EE"])
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3eaf0")
        ax.locator_params(axis="y", nbins=4)
    fig.text(
        0.074,
        0.477,
        r"RMS in parts per million. Normalize TT and EE by their auto powers, TE by $\sqrt{C_\ell^{TT} C_\ell^{EE}}$.",
        fontsize=9.5,
        color="#53677d",
    )
    fig.legend(
        handles,
        LABELS,
        frameon=False,
        ncols=3,
        bbox_to_anchor=(0.50, 0.467),
        loc="upper center",
        fontsize=11,
    )
    fig.text(0.074, 0.371, "Paired shift toward tight CLASS", fontsize=13, weight="bold")
    ax = fig.add_axes([0.123, 0.111, 0.438, 0.224])
    summary = fig.add_axes([0.614, 0.111, 0.337, 0.224])
    summary.axis("off")
    for j, r in enumerate(refs):
        a = np.asarray(
            [[r["parameters"][k][i] for k in PARAMS] for i in ("shift_in_sd", "mcse_in_sd")]
        )
        ax.errorbar(
            a[0],
            np.arange(6) + 0.24 * (j - 1),
            xerr=a[1],
            fmt="o",
            ms=4,
            elinewidth=1.3,
            capsize=2,
            capthick=1,
            color=COLORS[j],
        )
    ax.set_yticks(np.arange(6), PARAM_LABELS)
    ax.invert_yaxis()
    ax.axvline(0, color="#8191a1", lw=1.0, zorder=0)
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="x", color="#e4e9ef", zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    summary.text(0, 1.17, "Full Planck score", fontsize=13, weight="bold")
    summary.text(
        0, 0.94, "Centered RMS of log-likelihood differences", color="#53677d", fontsize=9.5
    )
    for j, r in enumerate(refs):
        y = 0.70 - 0.23 * j
        summary.text(0, y, LABELS[j], fontsize=10, weight="bold", color=COLORS[j])
        summary.text(0.58, y, f"{r['centered_rms']:.4f}", fontsize=11, ha="right", weight="bold")
        summary.text(
            0.98,
            y,
            f"{r['changed_simall']} lowE changes",
            fontsize=9.2,
            ha="right",
            color="#475c74",
        )
    summary.text(
        0, -0.02, "Plik TTTEEE, Commander TT and raw SimAll EE", color="#53677d", fontsize=9
    )
    fig.text(
        0.07,
        0.032,
        "Mean shifts in posterior SD with ±1 paired MCSE. Reweighting uses the same positions throughout. No lensing reconstruction.",
        color="#53677d",
        fontsize=9.3,
    )
    for ext in (".pdf", ".png"):
        fig.savefig(out.with_suffix(ext), dpi=188)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "gpu", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    draw(json.loads(args.cpu.read_text()), json.loads(args.gpu.read_text()), args.out)
