"""Plot measured projection and end-to-end HMC costs from the T4 reports."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
INK = "#142c41"
MUTED = "#496376"
BLUE = "#30668a"
GREEN = "#00816e"
LIGHT = "#e2e9ed"


def make():
    benchmark = json.loads((ROOT / "measurements.json").read_text())["benchmark"]
    pilot = json.loads((ROOT / "paired.json").read_text())
    fig = plt.figure(figsize=(11.4, 7.3), facecolor="white")
    fig.text(.06, .927, "How a faster projection changes Planck HMC", size=21, weight="bold", color=INK)
    fig.text(.06, .873, "ABCMB  /  Tesla T4  /  two cosmologies per evaluation  /  synchronized wall time", size=11, color=MUTED)

    def axes(box, limit, interval):
        ax = fig.add_axes(box)
        ax.spines[:].set_visible(False)
        ax.set_xlim(0, limit)
        ax.set_ylim(-.58, 1.58)
        ax.xaxis.set_major_locator(MultipleLocator(interval))
        ax.tick_params(length=0, pad=7, labelcolor=MUTED, labelsize=10)
        ax.grid(axis="x", color=LIGHT, lw=.9)
        ax.set_axisbelow(True)
        ax.set_yticks([1, 0], ["Native", "Cached"])
        return ax

    for pos, key, title, limit, step in [
        (.135, "forward", "Forward projection + lensing", 4.25, 1.),
        (.622, "jac", "With six spectral derivatives", 8.5, 2.),
    ]:
        ax = axes([pos, .60, .332, .173], limit, step)
        ax.set_title(title, loc="left", pad=13, color=INK, size=12, weight="bold")
        for i, name in enumerate(("native", "float32")):
            val = benchmark[name][key]["mean_s"]
            ax.barh(1-i, val, height=.55, color=[BLUE, GREEN][i])
            ax.text(val + limit * .035, 1-i, f"{val:.3f} s", color=INK, va="center", size=10)
        ax.text(.88, .267, f"{benchmark['float32'][key]['ratio']:.2f}×", color=GREEN,
                va="center", ha="right", weight="bold", size=12, transform=ax.transAxes)

    ax = axes([.135, .234, .806, .173], 62, 10)
    ax.set_title("One HMC round  /  two chains, two Verlet steps each", loc="left",
                 pad=14, color=INK, size=13, weight="bold")
    labels = ["Background", "Perturbations", "Projection + lensing", "Other"]
    colors = ["#7397b2", INK, GREEN, "#ced9df"]
    for i, name in enumerate(("native", "hmc")):
        total = pilot[name]["mean_round_s"]
        t = pilot[name]["mean_stages_s"]
        left = 0.
        for j, val in enumerate([t["bg"], t["pe"], t["cls"], total - t["bg"] - t["pe"] - t["cls"]]):
            ax.barh(1-i, val, left=left, height=.61, color=colors[j],
                    label=labels[j] if not i else None)
            if val > 3:
                ax.text(left + val / 2, 1-i, f"{val:.2f}", color="white", ha="center", va="center",
                        size=10, weight="bold")
            left += val
        ax.text(total + .55, 1-i, f"{total:.2f} s", color=INK, va="center", weight="bold")
    fig.legend(loc="upper left", bbox_to_anchor=(.123, .175), frameon=False, ncol=4,
               labelcolor=MUTED, handlelength=1.35, columnspacing=2.6, fontsize=10)
    fig.text(.06, .075, "Top panels average four warm calls. HMC averages two rounds per variant in a separate paired pilot.",
             color=MUTED, size=10)
    fig.text(.06, .04, "Only interior HMC forces use the FP32 cache. Both endpoints use native spectra and the original Planck lowE.",
             color=MUTED, size=10)
    fig.savefig(ROOT / "cost.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    make()
