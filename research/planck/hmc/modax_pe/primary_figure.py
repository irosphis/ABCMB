"""Plot synchronized conditional costs and paired theory changes from primary_report."""

import argparse
import json
from pathlib import Path

import numpy as np

RUNS = (
    ("moving", "Moving · cubic", "DDD"),
    ("quintic", "Moving · quintic", "DDD"),
    ("early64", "Shared · quintic", "DSS"),
    ("single", "Shared · cubic", "SSS"),
    ("corrected", "Shared · quintic", "SSS"),
    ("offset", "Shared · quintic · offset", "SSS"),
    ("batch", "Shared · quintic · batch", "SSS"),
    ("disco", "DISCO conditional", "FP32"),
)
NAMES = ("omega_b", "omega_c", "h", "tau", "ln1e10As", "ns")
LABELS = (r"$\omega_b$", r"$\omega_c$", r"$H_0$", r"$\tau$", r"$\ln(10^{10}A_s)$", r"$n_s$")


def extract(report):
    if (
        not report["conditional_disco"]
        or report["positions"] != 1152
        or report["cpu_sky_check"]["count"] != 1152 * len(RUNS)
    ):
        raise ValueError("Expected all eight verified calculations at all 1,152 positions")
    a = []
    for key, _, _ in RUNS:
        costs = report["costs"][key]
        if costs["warm_calls"] != 60:
            raise ValueError("Need the same 60 timed groups")
        comparison = report["comparisons"][key + "_to_tight"]
        prior = comparison["parameters"]
        a.append(
            [
                costs["ode_s"],
                costs["projection_with_score_s"],
                comparison["centered_rms"],
                comparison["source_kish_fraction"],
                *(prior[k]["shift_in_sd"] for k in NAMES),
            ]
        )
    a = np.array(a)
    if not np.isfinite(a).all() or (a[:, :2] <= 0).any():
        raise ValueError("Invalid timing or parameter change")
    return a


def plot(report, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    a = extract(report)
    total = a[:, :2].sum(1)
    ink, sub, rule = "#112f43", "#466177", "#d4e0e8"
    navy, sea = "#275e8c", "#33a294"
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "mathtext.fontset": "dejavusans",
        }
    )
    fig = plt.figure(figsize=(13.4, 8.3), facecolor="#f7f9fc")
    fig.text(
        0.042, 0.927, "Planck 2018    /    Cost and numerical accuracy", fontsize=20, weight="bold"
    )
    fig.text(
        0.043,
        0.882,
        f"{report['device']}    ·    {report['positions']:,} shared positions    ·    Plik TTTEEE, Commander TT and SimAll EE    ·    No lensing reconstruction",
        color=sub,
        fontsize=11,
    )
    fig.text(0.044, 0.804, "Synchronized GPU work per 16 positions", weight="bold", fontsize=13)
    for x, c, label in ((0.044, navy, "Evolution"), (0.158, sea, "Projection and score")):
        fig.add_artist(Rectangle((x, 0.761), 0.013, 0.018, transform=fig.transFigure, color=c))
        fig.text(x + 0.020, 0.763, label, color=sub)
    fig.text(0.447, 0.763, "Seconds", weight="bold", ha="right")
    fig.text(0.535, 0.763, "RMS Δlog L", weight="bold", ha="center")
    fig.text(0.606, 0.804, "Mean shift to tight CLASS", weight="bold", fontsize=13)
    fig.text(0.606, 0.763, "In posterior standard deviations", color=sub)
    ax = fig.add_axes([0.04, 0.290, 0.92, 0.423])
    ax.set_xlim(0, 1)
    ax.set_ylim(7.5, -0.5)
    ax.axis("off")
    cmap = LinearSegmentedColormap.from_list("shifts", ["#e3ad7c", "#f4f7fa", "#7bbfd2"])
    cells = np.linspace(0.614, 0.968, len(NAMES))
    for col, label in zip(cells, LABELS):
        ax.text(col, -0.59, label, ha="center", va="bottom", fontsize=10)
    maximum = total.max()
    limit = 0.10
    for i, (_, name, precision) in enumerate(RUNS):
        if i == 7:
            ax.axhspan(i - 0.49, i + 0.49, color="#e4ebf1", zorder=-1)
        if i in (0, 2, 3, 7):
            ax.axhline(i - 0.5, color=rule, lw=1.0)
        ax.text(0.004, i, name, va="center", fontsize=9.8)
        ax.text(0.212, i, precision, ha="right", va="center", fontsize=9.3, color=sub)
        start = 0.23
        for seconds, c in zip(a[i, :2], (navy, sea)):
            w = 0.154 * seconds / maximum
            ax.barh(i, w, left=start, height=0.46, color=c)
            start += w
        ax.text(0.442, i, f"{total[i]:.3f}", weight="bold", ha="right", va="center", fontsize=10)
        ax.text(0.538, i, f"{a[i, 2]:.3f}", ha="center", va="center", fontsize=10)
        for x, value in zip(cells, a[i, 4:]):
            color = cmap(float(np.clip(0.5 + 0.5 * value / limit, 0, 1)))
            ax.add_patch(Rectangle((x - 0.033, i - 0.43), 0.066, 0.86, facecolor=color))
            ax.text(x, i, f"{value:+.3f}", ha="center", va="center", fontsize=9)
    ax.axhline(7.5, color=rule, lw=1.0)
    fig.text(0.043, 0.238, "Reading the comparison", weight="bold", fontsize=11)
    notes = [
        "Each time averages 60 warm groups. The host thermal solve, compilation, saving and sampler are excluded. DISCO uses the supplied midpoint.",
        "D and S select double or single precision in each perturbation system. Shared paths use FP32 radial tables. Batch keeps the offset recurrence.",
        "RMS removes a constant likelihood difference. Cells show the reweighted CLASS mean minus each estimate. Color saturates at ±0.10 SD.",
        f"Relative weight ESS ranges from {a[:, 3].min():.1%} to {a[:, 3].max():.1%}. It measures overlap with the retained sample. See the JSON for paired Monte Carlo errors.",
        "The physical approximations and grids differ. The timings compare forward work at the same positions and do not measure sampling speed.",
    ]
    for i, line in enumerate(notes):
        fig.text(0.043, 0.199 - i * 0.033, line, color=sub, fontsize=9.4)
    fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out.with_suffix(".png"), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    plot(json.loads(options.report.read_text()), options.out)
