"""Render the four research figures from checked-in measurements."""

import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, MUTED, LIGHT = "#142F42", "#496579", "#CFDFEB"
BLUE, TEAL, GREY, AMBER = "#3966A1", "#007D71", "#658197", "#B85A18"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def label(fig, y, text, size=11, color=MUTED, x=0.06, bold=False):
    return fig.text(x, y, text, color=color, fontsize=size, va="center",
                    weight="bold" if bold else "normal")


def heading(fig, y, text):
    label(fig, y, text, 15, INK, bold=True)


def page(title, subtitle):
    fig = plt.figure(figsize=(12, 8), facecolor="white")
    label(fig, 0.935, title, 22, INK, bold=True)
    label(fig, 0.873, subtitle, 12)
    return fig


def save(fig, path):
    fig.savefig(ROOT / path, dpi=150)
    plt.close(fig)


def bars(fig, bottom, height, names, values, colors, unit=" s", perturbations=None):
    """Show warm means or medians, optionally highlighting perturbation time."""
    ax = fig.add_axes([0.26, bottom, 0.70, height])
    ax.set_axis_off()
    vmax = max(values)
    ax.set_xlim(0, 1.2 * vmax)
    ax.set_ylim(len(values) - 0.5, -0.5)
    for i, (name, value, color) in enumerate(zip(names, values, colors, strict=True)):
        ax.text(-0.02 * vmax, i, name, ha="right", va="center", fontsize=12, color=INK)
        ax.barh(i, value, height=0.58, color=color if perturbations is None else LIGHT)
        if perturbations is not None:
            pe = perturbations[i]
            ax.barh(i, pe, height=0.58, color=color)
            ax.text(0.012 * vmax, i, f"{pe:.2f} s", color="white", va="center", fontsize=11)
        ax.text(value + 0.02 * vmax, i, f"{value:.2f}{unit}", color=INK,
                weight="bold", va="center", fontsize=12)


def scheduling():
    data = read("chord_steps.json")
    jobs = read("measurements.json")["sampling"]["jobs"]
    size, width = data["grid_size"], data["group_size"]
    samples = data["index_and_attempts"]
    indices, counts = zip(*samples)
    fig = page("From adaptive steps to two-chain sampling",
               "ABCMB   /   Planck 2018 Plik TTTEEE + Commander TT + SimAll EE   /   FP64")
    heading(fig, 0.78, "Adaptive step counts across the wavenumber grid")
    ax = fig.add_axes([0.125, 0.505, 0.81, 0.225])
    ax.axhline(max(counts), ls="--", color=AMBER, label="Full-batch maximum")
    grouped = 0
    for start in range(0, size, width):
        stop = min(start + width, size)
        peak = max(n for i, n in samples if start <= i < stop)
        grouped += peak * width  # The solver pads even the final block to full width.
        ax.fill_between([start, stop], 0, peak, alpha=0.14, color=TEAL)
        ax.hlines(peak, start, stop, color=TEAL, lw=2,
                  label="Group maxima" if start == 0 else None)
    ax.plot(indices, counts, ".-", color=INK, label=f"{len(indices)} sampled modes")
    ax.set(xlim=(0, size), ylim=(0, 1120), ylabel="Attempted steps",
           xlabel="Wavenumber index on the original grid")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncols=3)
    full = size * max(counts)
    label(fig, 0.397, f"Estimated work from sampled maxima, including padding"
          f"     {full:,} → {grouped:,} mode steps  ({grouped / full - 1:+.1%})")
    heading(fig, 0.315, "Warm wall time per two-chain round on two L4 instances")
    bars(fig, 0.105, 0.18, ["A   Python loop", "A   Outer scan", "B   Grouped scan",
                           "B   Grouped matrix"],
         [jobs[k]["mean_s"] for k in ("python", "scan", "chord", "matrix")],
         [GREY, BLUE, TEAL, GREY])
    label(fig, 0.053, "Four warm rounds per method. Each chain proposes one cosmology"
          " and four nuisance updates per round.")
    save(fig, "performance.png")


def schur():
    data = read("schur/measurements.json")
    runs = data["runs"]
    times = runs["split"]["parts_s"]
    algebra = data["algebra"]["measurements"]
    fig = page("Block solves for the multipole hierarchies",
               "NVIDIA L4   /   JAX 0.8.1   /   FP64   /   601 wavenumbers   /   Two chains   /   Planck 2018")
    fraction = times["perturbations"] / times["total"]
    heading(fig, 0.78, f"Perturbations account for {fraction:.1%} of baseline runtime")
    parts = [times["perturbations"], times["background"], times["spectra"],
             times["proposal"] + times["metropolis"]]
    ax = fig.add_axes([0.06, 0.682, 0.88, 0.065])
    ax.set_axis_off()
    ax.set_xlim(0, times["total"])
    names = ["Perturbations", "Background + HyRex", "Spectra + lensing", "Proposals + MH"]
    for i, (name, seconds, color) in enumerate(zip(names, parts, [BLUE, AMBER, TEAL, GREY])):
        ax.barh(0, seconds, left=sum(parts[:i]), color=color)
        value = f"{seconds:.2f} s" if seconds >= 0.1 else f"{seconds * 1000:.1f} ms"
        label(fig, 0.647, name, color=color, x=0.06 + i * 0.225, bold=True)
        label(fig, 0.608, value, x=0.06 + i * 0.225)
    label(fig, 0.549, "Separate stage timings averaged over four warm rounds.")
    values = [algebra[key]["combined"]["median_ms"] for key in ("original", "pallas", "schur")]
    heading(fig, 0.463, f"Factorization and 36 solves  ·  {values[0] / values[2]:.2f}× speedup")
    bars(fig, 0.276, 0.16, ["Baseline", "Pallas", "JAX block solver"], values,
         [BLUE, GREY, TEAL], unit=" ms")
    heading(fig, 0.221, f"Full sampling loop  ·  {data['speedup']:.2f}× baseline throughput")
    bars(fig, 0.082, 0.108, ["Baseline", "JAX block solver"],
         [runs[key]["mean_s"] for key in ("original", "schur")], [BLUE, TEAL])
    label(fig, 0.042, "Isolated operator times are medians of 12 groups."
          " Sampling times are means per round over four warm rounds.")
    save(fig, "schur/timing.png")


def hmc():
    data = read("hmc/measurements.json")
    conditional = read("hmc/conditioned.json")
    fig = page("Cost of differentiation and sampling efficiency",
               "ABCMB   /   Planck 2018 Plik TTTEEE + Commander TT + SimAll EE   /   FP64")
    heading(fig, 0.773, f"L4 evaluation with gradients costs {data['R']:.2f}× a forward evaluation")
    label(fig, 0.717, "Two chains, 27 parameters. Dark bars show perturbations."
          " Light segments cover the other stages.")
    times = [data["timings"][k] for k in ("f", "g")]
    bars(fig, 0.525, 0.155, ["Forward only", "Forward + gradient"],
         [t["mean_s"] for t in times], [BLUE, BLUE],
         perturbations=[t["stages_s"]["pe"] for t in times])
    label(fig, 0.486, "Synchronized warm means. Each two-step HMC proposal requires two new gradients.")
    heading(fig, 0.39, "CPU sampling at fixed cosmology and spectra")
    label(fig, 0.335, "Median bulk ESS/s across 21 nuisance parameters."
          " Four chains of 4,096 rounds each, discarding the first 1,024.")
    bars(fig, 0.15, 0.15, ["Random walk", "HMC"],
         [conditional[k]["median_ess_per_s"] for k in ("rw", "hmc")], [GREY, TEAL], unit="")
    label(fig, 0.107, f"The {conditional['ratio']:.1f}× ratio is provisional."
          f" Random walk had a maximum R-hat of {conditional['rw']['rhat_max']:.3f}.", color=AMBER)
    label(fig, 0.056, "The conditional run excludes spectrum solves. Joint cosmological ESS/s remains unmeasured.")
    save(fig, "hmc/hmc.png")


def implicit():
    full = read("hmc/implicit/full.json")["times"]
    packed = read("hmc/implicit/grouped.json")["times"]
    cpu = read("hmc/implicit/cpu.json")
    fig = page("Cost of perturbation sensitivities",
               "ABCMB   /   Flat ΛCDM   /   Two cosmologies in parallel   /   FP64   /   Synchronized warm means")
    heading(fig, 0.773, "Full evaluation with gradients on NVIDIA L4")
    label(fig, 0.715, "Four batches per method. Each includes 601 wavenumbers,"
          " lensed spectra up to ℓ = 2508, and Planck likelihoods.")
    times = [full["reference"], full["g"], packed["matched"]]
    bars(fig, 0.45, 0.234, ["Through iterations", "Direct implicit", "Grouped implicit"],
         [t["mean"] for t in times], [GREY, BLUE, TEAL],
         perturbations=[t["per_stage"]["pe"] for t in times])
    label(fig, 0.397, "Dark bars show perturbations. Light segments cover background,"
          " thermal history, spectra, lensing, and scoring.")
    heading(fig, 0.306, "Perturbations alone on a small CPU grid")
    label(fig, 0.249, "38 wavenumbers, ℓ up to 64. Each pair ran in its own process with two warm calls per method.")
    for i, (key, name) in enumerate([("cpu", "Direct implicit"), ("cpucompact", "Tridiagonal")]):
        timing = cpu[key]["times_including_first"]
        old, new = (mean(timing[k][1:]) for k in ("original", "implicit"))
        label(fig, 0.171, f"Baseline {old:.2f} s  →  {name} {new:.2f} s",
              12, [BLUE, TEAL][i], 0.06 + 0.46 * i, True)
        label(fig, 0.124, f"Change in perturbation time  {new / old - 1:+.1%}", x=0.06 + 0.46 * i)
    label(fig, 0.049, "The GPU and CPU tests use different grids and timing scopes."
          " Neither measures effective samples per second.")
    save(fig, "hmc/implicit/timing.png")


if __name__ == "__main__":
    scheduling()
    schur()
    hmc()
    implicit()
