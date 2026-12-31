"""Rebuild the physical-chain and fixed-position comparisons from a checked archive."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

INK, FAINT, TEAL, BLUE, WARM = "#102942", "#485F76", "#00786F", "#4474AB", "#B54F20"
MUTED, LIGHT = "#C1CFDD", "#E9F1F7"


def read(path):
    return json.loads(path.read_text())


def save(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def compare(folder):
    """The DISCO allocation uses the midpoint from the original primary replay."""
    original = read(folder / "accuracy-t4.json")
    products = read(folder / "product-t4.json")
    lens = read(folder / "residual-t4.json")
    for data in (original, products, lens):
        for key in ("stream_sha256", "input_sha256", "device", "jax", "positions"):
            if data[key] != original[key]:
                raise ValueError("The physical population or execution platform changed")
        if data["positions"] != 1152 or data["device"] != "Tesla T4":
            raise ValueError("Unexpected data set")
    if original["conditional_disco"]["supplied"] != "ABCMB midpoint":
        raise ValueError("Unknown DISCO conditioning")
    runs = [
        (original, "quintic", "ABCMB   /   Moving FP64"),
        (original, "batch", "Shared SSS, batched lensing"),
        (products, "separate32", "FP32 source products"),
        (lens, "separate32", "Batched thermal inputs"),
        (lens, "time224", "224 time columns"),
        (lens, "residual", "Full lensing correction"),
        (lens, "window", "Tapered correction"),
        (original, "disco", "DISCO   /   Conditional"),
    ]
    total = original["costs"]["disco"]["total_s"]
    for data, key, label in runs:
        t = data["costs"][key]
        if t["warm_calls"] != 60 or not np.isclose(
            t["ode_s"] + t["projection_with_score_s"], t["total_s"], rtol=1e-12, atol=0
        ):
            raise ValueError("Missing or mismatched synchronized stages")
        yield dict(
            label=label,
            allocation=(
                "original" if data is original else "product" if data is products else "lens"
            ),
            method=key,
            warm_groups=t["warm_calls"],
            evolution_ms=1000 * t["ode_s"],
            sky_and_score_ms=1000 * t["projection_with_score_s"],
            total_ms=1000 * t["total_s"],
            relative_to_disco=t["total_s"] / total,
            centered_rms=data["comparisons"][key + "_to_tight"]["centered_rms"],
        )


def page(title, sub, topic, number):
    fig = plt.figure(figsize=(11.7, 8.27), facecolor="white")
    fig.text(
        0.047,
        0.938,
        "ABCMB    /    PLANCK 2018     +     TESLA T4",
        color=TEAL,
        fontsize=10.3,
        weight="bold",
    )
    fig.text(0.952, 0.938, topic.upper(), fontsize=10.3, color=FAINT, ha="right", weight="bold")
    fig.text(0.047, 0.859, title, color=INK, weight="bold", fontsize=22)
    fig.text(0.047, 0.811, sub, color=FAINT, fontsize=10.7)
    rule(fig, 0.785)
    rule(fig, 0.074)
    fig.text(
        0.047,
        0.036,
        "Full Plik TTTEEE   +   Commander TT   +   SimAll EE     /     Lensed CMB, no reconstruction likelihood",
        color=FAINT,
        fontsize=9,
    )
    fig.text(0.953, 0.036, f"{number}   /   4", color=TEAL, fontsize=9, weight="bold", ha="right")
    return fig


def rule(fig, y, color=MUTED):
    fig.add_artist(
        plt.Line2D((0.047, 0.953), (y, y), color=color, linewidth=0.75, transform=fig.transFigure)
    )


def text(fig, x, y, value, *, size=10.3, color=INK, bold=False, ha="left"):
    fig.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        va="center",
        ha=ha,
    )


def bar(fig, x, y, width, color, h=0.018):
    fig.add_artist(
        plt.Rectangle((x, y - h / 2), width, h, color=color, transform=fig.transFigure, linewidth=0)
    )


def header(fig, labels, y):
    for x, label, right in labels:
        text(fig, x, y, label, color=FAINT, size=9.5, bold=True, ha="right" if right else "left")
    rule(fig, y - 0.03)


def sampler_page(folder):
    data = read(folder / "physical-hmc.json")
    names = [
        ("livepool", "Fresh gradient, FP64"),
        ("primary", "Stored force, FP64"),
        ("offset", "Batched angular sum"),
        ("opacity", "Opacity cells"),
        ("combined", "CPU batches + time panels"),
        ("frame", "Fitted HMC metric"),
    ]
    for key, _ in names:
        s = data[key]
        if s["chains"] != (16 if key == "livepool" else 32):
            raise ValueError("Changed schedule")
        full = s["wall_s"] + s["pilot_derivative_first_s"] + s["offline_build_s"]
        np.testing.assert_allclose(full, s["first_use_s"])
        np.testing.assert_allclose(s["chains"] / s["warm_round_s"], s["proposals_per_s"])
        for kind in ("tail", "bulk"):
            np.testing.assert_allclose(
                s["min_ess_" + kind] / full, s[f"min_{kind}_ess_per_s_first_use"]
            )
    fig = page(
        "From physical proposals to effective samples",
        "Split HMC with a conditional foreground update. Every HMC proposal receives a direct Boltzmann solve and a full likelihood test.",
        "Posterior runs",
        1,
    )
    header(
        fig,
        [
            (0.047, "Algorithm", False),
            (0.345, "Chains", True),
            (0.375, "Warm proposals / s", False),
            (0.667, "First use", True),
            (0.755, "Max R-hat", True),
            (0.851, "Bulk ESS/s", True),
            (0.952, "Tail ESS/s", True),
        ],
        0.743,
    )
    for j, (key, name) in enumerate(names):
        r = data[key]
        y = 0.678 - 0.059 * j
        color = TEAL if j >= 4 else BLUE if j > 1 else FAINT
        if j == 2:
            rule(fig, y + 0.03, LIGHT)
        text(fig, 0.047, y, name + ("" if r["passes_cuts"] else " *"), bold=j >= 4, size=10)
        text(fig, 0.344, y, str(r["chains"]), ha="right")
        bar(fig, 0.376, y, 0.139 * r["proposals_per_s"] / 21, color)
        text(fig, 0.565, y, f"{r['proposals_per_s']:.2f}", ha="right", color=color, bold=True)
        text(fig, 0.667, y, f"{r['first_use_s'] / 60:.1f} min", ha="right")
        text(
            fig,
            0.755,
            y,
            f"{r['max_rhat']:.4f}",
            ha="right",
            color=INK if r["passes_cuts"] else WARM,
        )
        for x, k in ((0.851, "bulk"), (0.952, "tail")):
            text(
                fig,
                x,
                y,
                f"{r[f'min_{k}_ess_per_s_first_use']:.3f}",
                color=color,
                ha="right",
                bold=j >= 4,
            )
    rule(fig, 0.346)
    text(fig, 0.047, 0.309, "How to read the rates", size=12.1, bold=True)
    notes = [
        "Warm throughput counts all 32 proposed endpoints per round in the lower five rows, including rejections. The first row uses 16.",
        "ESS/s uses the weakest of 27 parameters and charges sampler startup, discarded rounds and any separate pilot and kernel build.",
        "The last two rows each include 421.2 s for the reused derivative bank and 176.2 s for offline compilation. Package installation,",
        "data transfer and independent audits are outside the clock. Matched chains share random inputs. Do not combine their samples.",
        "The bottom four use a different grid and mixed precision. All six pass the mixing and lowE reversal checks.",
        "The fitted metric freezes after round 64. All 32-chain runs discard 96 of 384 rounds, leaving 9,216 draws per run.",
    ]
    for i, line in enumerate(notes):
        text(fig, 0.047, 0.27 - i * 0.030, line, size=9.7, color=FAINT)
    return fig


def value_page(rows, lens):
    change = lens["comparisons"]["time224_to_window"]["changed_simall"]
    count = lens["positions"]
    fig = page(
        "How much device time is still spent in each stage?",
        "The same 1,152 physical inputs on T4s. Per 16 cosmologies, 60 warm groups after 12 initial groups. No sampler timing on this page.",
        "Fixed positions",
        2,
    )
    header(
        fig,
        [
            (0.047, "Calculation", False),
            (0.320, "Evolution", False),
            (0.43, "Projection and score", False),
            (0.748, "Total ms", True),
            (0.842, "Ratio", True),
            (0.952, "Score RMS", True),
        ],
        0.748,
    )
    bar(fig, 0.303, 0.748, 0.011, TEAL, h=0.014)
    bar(fig, 0.413, 0.748, 0.011, BLUE, h=0.014)
    for j, row in enumerate(rows):
        y = 0.687 - 0.050 * j
        if j in (3, 7):
            rule(fig, y + 0.025, LIGHT)
        text(fig, 0.047, y, row["label"], size=10, bold=j in (4, 6, 7))
        left = 0.303
        for metric, color in (("evolution_ms", TEAL), ("sky_and_score_ms", BLUE)):
            width = 0.315 * row[metric] / max(r["total_ms"] for r in rows)
            bar(fig, left, y, width, color, h=0.023)
            left += width
        for x, val in (
            (0.748, f"{row['total_ms']:,.1f}"),
            (0.842, f"{row['relative_to_disco']:.2f}×"),
            (0.952, f"{row['centered_rms']:.4f}"),
        ):
            text(fig, x, y, val, ha="right", bold=j in (4, 6, 7), color=WARM if j == 7 else INK)
    rule(fig, 0.301)
    text(fig, 0.047, 0.267, "What this comparison can establish", size=12.1, bold=True)
    notes = [
        "Ratios use DISCO as the denominator. The last four ABCMB settings project each shared perturbation history in balanced order.",
        "ABCMB times exclude CPU thermal preparation. DISCO receives an externally supplied ABCMB reionization midpoint. Both include",
        "the three Planck scores. Grids, neutrino and recombination treatments, approximations and stage boundaries differ across solvers.",
        "Score RMS is the standard deviation of the total log-likelihood difference from tight CLASS after removing a constant offset.",
        "Only the 224-column calculation appears in the last two sampling runs on page 1. Both residual methods are fixed-input tests.",
        f"The tapered window changed {change:,} of {count:,} SimAll scores compared with the 224-column calculation. It remains experimental.",
    ]
    for i, line in enumerate(notes):
        text(fig, 0.047, 0.228 - i * 0.026, line, size=9.65, color=FAINT)
    return fig


def frame_page(folder):
    detail = read(folder / "frame-result.json")
    sampled = read(folder / "physical-hmc.json")
    estimates = read(folder / "frame-transfer.json")
    with (folder / "alternate-constraints.csv").open() as source:
        rows = {(r["run"], r["parameter"]): r for r in csv.DictReader(source)}

    fig = page(
        "What changed when the HMC metric was fitted?",
        "The same numerical target and random inputs. Each pair shows the original pilot metric (blue) and the frozen fit (green).",
        "Proposal geometry",
        3,
    )
    header(
        fig,
        [
            (0.047, "Parameter", False),
            (0.305, "Lag product", True),
            (0.48, "Expected jump", True),
            (0.628, "Forecast", True),
            (0.787, "Bulk ESS/s", True),
            (0.948, "Tail ESS/s", True),
        ],
        0.743,
    )
    names = {
        "omega_b": "Baryon density",
        "omega_c": "Cold matter",
        "h": "Hubble constant",
        "tau": "Optical depth",
        "ln1e10As": "Log amplitude",
        "ns": "Scalar tilt",
    }
    for i, (key, name) in enumerate(names.items()):
        y = 0.68 - i * 0.06
        if i == 3:
            rule(fig, y + 0.03, LIGHT)
        text(fig, 0.047, y, name, size=10.4, bold=True)
        point = detail["parameters"][key]
        text(
            fig,
            0.628,
            y,
            f"{point['transferred']['mean']:.2f} ± {point['transferred']['se']:.2f}",
            size=10,
            color=FAINT,
            ha="right",
        )
        for j, (tag, part, color) in enumerate(
            [("combined", "original", BLUE), ("frame", "fitted", TEAL)]
        ):
            x = point[part]
            metrics = rows[tag, key]
            seconds = sampled[tag]["first_use_s"]
            for end, val in (
                (0.305, x["lag_product"]),
                (0.48, x["expected_jump"]["mean"]),
                (0.787, float(metrics["ess_bulk"]) / seconds),
                (0.948, float(metrics["ess_tail"]) / seconds),
            ):
                text(
                    fig,
                    end - (1 - j) * 0.065,
                    y,
                    f"{val:.2f}",
                    color=color,
                    ha="right",
                    bold=bool(j),
                    size=10.6,
                )
    rule(fig, 0.34)
    a = detail["acceptance"]
    h = detail["prefix_differences"]
    text(fig, 0.047, 0.304, "Acceptance and persistence", bold=True, size=12.1)
    notes = [
        f"Mean acceptance probability changed from {a['original']['mean']:.3f} to {a['fitted']['mean']:.3f} after discards. The original-position estimate for the fitted metric was {estimates['fitted_acceptance']['mean']:.3f}.",
        "Lag product uses consecutive states centered and scaled by the pre-step population. Expected jumps use squared distance",
        "in units of the original variance, weighted by the full acceptance probability. The forecast reweights the original endpoints",
        "using the metric actually fitted in the second run. Its error is one standard error across 32 chain averages.",
        f"Within the first 64 rounds, {h['accepted']} of {detail['prefix_proposals']:,} main decisions already differed. The fit and forecast prefixes differ. Each run",
        "uses one warmup population. Rate estimates charge the full first-use clock. The rows here cover only the six cosmological parameters.",
    ]
    for i, line in enumerate(notes):
        text(fig, 0.047, 0.264 - i * 0.029, line, size=9.6, color=FAINT)
    return fig


def foreground_page(folder):
    fig = page(
        "What can we do with the unused proposals?",
        "100 GHz point-source amplitude. Points show means and horizontal lines span two Monte Carlo standard errors on either side.",
        "Foreground means",
        4,
    )
    with (folder / "foreground-means.csv").open() as f:
        rows = {
            (r["run"], r["method"]): r
            for r in csv.DictReader(f)
            if r["block"] == "32" and r["parameter"] == "ps_A_100_100"
        }
    axis = fig.add_axes([0.252, 0.431, 0.435, 0.27])
    for edge in axis.spines.values():
        edge.set_visible(False)
    axis.set_xticks([259, 260, 261, 262])
    axis.tick_params(colors=FAINT, labelsize=9.5, length=0, pad=5)
    axis.set(xlim=(258.85, 262.35), ylim=(-0.5, 2.5), yticks=[])
    axis.grid(axis="x", color=LIGHT, linewidth=1)
    header(
        fig,
        [
            (0.047, "Estimator", False),
            (0.264, "ABCMB  /  fitted metric", False),
            (0.513, "CLASS", False),
            (0.776, "Mean", True),
            (0.866, "MCSE", True),
            (0.948, "Δ / SE", True),
        ],
        0.743,
    )
    bar(fig, 0.246, 0.743, 0.011, TEAL, h=0.014)
    bar(fig, 0.495, 0.743, 0.011, WARM, h=0.014)
    for i, (method, label) in enumerate(
        [("raw", "Saved draws"), ("analytic", "Analytic conditional"), ("pool", "Candidate pool")]
    ):
        y = 0.431 + (2.5 - i) * 0.09
        text(fig, 0.047, y, label, bold=True)
        for key, color, offset in [("frame", TEAL, 0.148), ("reference", WARM, -0.148)]:
            item = rows[key, method]
            center, err = float(item["mean"]), float(item["mcse"])
            axis.errorbar(
                center,
                2 - i + offset,
                xerr=2 * err,
                marker="o" if key == "frame" else "s",
                markersize=6,
                capsize=3,
                lw=1.7,
                color=color,
            )
            text(fig, 0.776, y + 0.09 * offset, f"{center:.3f}", ha="right", color=color, bold=True)
            text(fig, 0.866, y + 0.09 * offset, f"{err:.3f}", ha="right", color=color)
        v = float(rows["frame", method]["pooled_mcse_units"])
        text(fig, 0.948, y, f"{v:+.2f}", ha="right", bold=True)
    rule(fig, 0.35)
    text(fig, 0.047, 0.313, "What the error bars measure", size=12.1, bold=True)
    notes = [
        "The last column divides ABCMB minus CLASS by the standard error of that mean difference. Errors use blocks of 32 rounds.",
        "The analytic estimator integrates ten Gaussian dust parameters and conditions on the other bounded amplitudes.",
        "The pool estimator averages all supported proposals and the current foreground, weighting by the target-to-proposal ratio.",
        "The fitted run had 121,121 supported candidates in 9,216 retained pools. All 18 foreground means had lower estimated variance.",
        "Both checks were chosen after inspecting the raw comparison. They reuse archived simulation draws with no new theory solve.",
        "These are mean estimates only. The posterior widths, contours, chain ESS and cosmological constraints use the raw samples.",
    ]
    for i, line in enumerate(notes):
        text(fig, 0.047, 0.274 - i * 0.030, line, size=9.6, color=FAINT)
    return fig


def main(folder, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    out.mkdir(exist_ok=True, parents=True)
    data = list(compare(folder))
    save(out / "conditional-costs.csv", data)
    with PdfPages(out / "ABCMB-execution.pdf") as pdf:
        for fig in (
            sampler_page(folder),
            value_page(data, read(folder / "residual-t4.json")),
            frame_page(folder),
            foreground_page(folder),
        ):
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.folder, args.output or args.folder)
