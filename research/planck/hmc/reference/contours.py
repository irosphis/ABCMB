"""Render six marginal posteriors from diagnose.py and export unsmoothed summaries."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve


LABELS = (r"$10^3\omega_b$", r"$\omega_c$", r"$h$", r"$\tau$",
          r"$\ln(10^{10}A_s)$", r"$n_s$")
SCALE = np.array([1000., 1., 1., 1., 1., 1.])
DECIMALS = (2, 4, 4, 4, 3, 4)
COLORS = ("#006c76", "#cb5425")
INK, MUTED, LINE = "#152d40", "#475e6f", "#d3dee3"
CAPTION = {"ABCMB-modax": "ABCMB modax   /   T4 HMC",
           "ABCMB": "ABCMB   /   T4 HMC", "Cobaya-CLASS": "CLASS   /   CPU Metropolis",
           "Cobaya-CLASS-HMC": "CLASS   /   CPU HMC",
           "Cobaya-CLASS-HMC-refined": "CLASS   /   CPU HMC, refined",
           "Cobaya-CLASS-HMC-tight": "CLASS   /   CPU HMC, tight",
           "ABCMB-modax-direct": "modax   /   direct HMC",
           "ABCMB-modax-direct-band164": "Direct HMC   /   164 modes",
           "ABCMB-modax-direct-band164-binary": "Direct HMC   /   164 modes, binary clock",
           "ABCMB-modax-direct-guarded164-binary": "Direct HMC   /   shared cap, binary clock",
           "ABCMB-modax-direct-band164-hydrogen": "Direct HMC   /   164 modes, H Rodas",
           "ABCMB-modax-direct-guarded164": "Direct HMC   /   shared step cap",
           "ABCMB-modax-direct-guarded164-hydrogen": "Direct HMC   /   shared cap, H Rodas",
           "ABCMB-split": "ABCMB   /   split HMC",
           "ABCMB-split-quintic": "Split HMC   /   quintic Cl",
           "ABCMB-split-weighted": "Split HMC   /   quintic Dl",
           "ABCMB-modax-direct-quintic": "Direct HMC   /   quintic Cl",
           "ABCMB-modax-direct-weighted": "Direct HMC   /   quintic Dl",
           "ABCMB-split-common-grid": "HMC   /   rescaled FP64",
           "ABCMB-split-common-grid-table32": "HMC   /   rescaled FP32 tables",
           "ABCMB-split-common-grid-table32-dss": "HMC   /   DSS trial",
           "ABCMB-split-common-grid-table32-sss": "HMC   /   SSS trial"}


CAPTION.update({
    key + "-" + method: title + note
    for key, title in CAPTION.items()
    if key.startswith(("ABCMB-modax-direct-band164", "ABCMB-modax-direct-guarded164"))
    for method, note in (("packed", ", 4 transfer columns"), ("sources", ", 5 sources"))
})


CAPTION.update({
    key + "-rotation": title.replace("Direct HMC", "Live rotation")
    for key, title in CAPTION.items()
    if key.startswith(("ABCMB-modax-direct-band164", "ABCMB-modax-direct-guarded164"))
})


# The interpolation choice is independent of the ODE and radial arithmetic.
CAPTION.update({
    key + suffix: title + label
    for key, title in CAPTION.items() if key.startswith("ABCMB-split-common-grid")
    for suffix, label in (("-quintic", ", quintic Cl"), ("-weighted", ", quintic Dl"))
})

CAPTION.update({
    key + suffix: title + label
    for key, title in CAPTION.items() if key.startswith("ABCMB-split-common-grid")
    for suffix, label in (("-opacity", ", opacity cells"), ("-lu", ", local LU"),
                          ("-opacity-lu", ", opacity cells, local LU"))
})

CAPTION.update({
    key + "-batched": title + ", batched CPU saves"
    for key, title in CAPTION.items() if key.endswith("-opacity-lu")
})

CAPTION.update({
    key + "-source32": title + ", FP32 sources"
    for key, title in CAPTION.items() if key.startswith("ABCMB-split-common-grid-table32")
})

CAPTION.update({
    key + suffix: title.split(", ")[0] + ", " + label
    for key, title in CAPTION.items() if key.endswith("-source32")
    for suffix, label in (("-compact", "compact lens, 224 times"),
                          ("-disco", "compact lens, banded LOS"))
})

CAPTION.update({
    key + "-time224": title + ", 224 time columns"
    for key, title in CAPTION.items() if key.endswith("-source32")
})


CAPTION.update({
    key + suffix: title + label
    for key, title in CAPTION.items() if key.startswith("ABCMB-split-common-grid")
    for suffix, label in (("-lens-full", ", full residual"), ("-lens-eighth", ", 1/8 residual"))
})


CAPTION.update({
    key + "-weighted" + str(n): title.split(", ")[0] + f", {n} modes, weighted, banded LOS"
    for key, title in CAPTION.items() if key.endswith("-disco") for n in (164,200)
})


CAPTION.update({
    key + "-" + profile: title.split(", ")[0] + f", 164 modes, {cap}, five fields"
    for key, title in CAPTION.items() if key.endswith("-disco")
    for profile, cap in (("combined164", "growth cap"), ("direct164", "standard cap"))
})


CAPTION.update({
    key + suffix: title + ", " + method
    for key, title in CAPTION.items()
    if key.endswith(("-opacity-lu-batched-source32-disco-combined164",
                     "-opacity-lu-batched-source32-disco-direct164"))
    for suffix, method in (
        ("-rodas", "Rodas5P chemistry"),
        ("-hydrogen", "Rodas5P hydrogen"),
        ("-binary", "Rodas5P binary clock"),
    )
})


def legend(run):
    """Keep the algorithm, numerical options and sample counts on distinct lines."""
    method, _, details = CAPTION[run["source"]].partition(", ")
    if run["source"].startswith("ABCMB-split-") and "-disco-" in run["source"]:
        method = "ABCMB   /   split HMC"
    elif run.get("warm_frame"):
        method = method.replace("HMC   /   ", "HMC   /   fitted metric, ")
    options = (details.replace("opacity cells", "opacity").replace("local LU", "LU")
               .replace("batched CPU saves", "CPU batches").replace("224 time columns", "224 times"))
    return method, options


def load(prefix):
    record = json.loads(prefix.with_suffix(".json").read_text())
    with np.load(prefix.with_suffix(".npz")) as f:
        x = f["x"]
        if list(f["names"]) != record["names"]:
            raise ValueError("Mismatched order")
    if x.shape != (record["kept_per_chain"], record["run"]["chains"], len(record["names"])):
        raise ValueError("Unexpected post-burn shape")
    x = x.reshape(-1, x.shape[-1])
    for i, name in enumerate(record["names"]):
        np.testing.assert_allclose(x[:, i].mean(), record["parameters"][name]["mean"],
                                   rtol=1.e-12, atol=1.e-12)
    return record, x[:, :6]*SCALE


def density(x, y, ex, ey, h=.24):
    """Smooth a 2D histogram with a Gaussian matched to the sample covariance."""
    bins = np.histogram2d(x, y, bins=(ex, ey))[0].T
    cov = np.cov(x, y)*h**2
    dx, dy = ex[1]-ex[0], ey[1]-ey[0]
    nx, ny = np.ceil(4.5*np.sqrt(cov.diagonal())/[dx, dy]).astype(int)
    xx, yy = np.meshgrid(np.arange(-nx, nx+1)*dx, np.arange(-ny, ny+1)*dy)
    uv = np.stack((xx, yy), axis=-1)
    kernel = np.exp(-.5*np.einsum("...i,ij,...j->...", uv, np.linalg.inv(cov), uv))
    pdf = np.maximum(0., fftconvolve(bins, kernel/kernel.sum(), mode="same"))
    s = np.sort(pdf.ravel())[::-1]
    levels = s[np.searchsorted(s.cumsum(), s.sum()*np.array([.95, .68]))]
    if not 0. < levels[0] < levels[1]:
        raise ValueError("Degenerate marginal")
    return pdf, levels


def export(records, filename):
    with filename.open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["source", "name", "mean", "sd", "q025", "q16", "median", "q84", "q975",
                    "rhat", "ess_bulk", "ess_tail", "mcse", "lag1"])
        for r in records:
            for name in r["names"]:
                v = r["parameters"][name]
                w.writerow([r["run"]["source"], name, v["mean"], v["sd"], *v["quantiles"],
                            v["rhat"], v["ess_bulk"], v["ess_tail"], v["mcse"], v["lag1"]])


def plot(first, second, filename, draft):
    sets = [load(p) for p in (first, second) if p]
    records, samples = zip(*sets)
    if any(r["names"] != records[0]["names"] for r in records):
        raise ValueError("Inconsistent parameter names")
    filename.parent.mkdir(exist_ok=True, parents=True)
    export(records, filename.with_suffix(".csv"))
    opts = {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
            "axes.labelsize": 14, "xtick.color": MUTED, "ytick.color": MUTED,
            "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": "#a9bcc6",
            "font.family": "DejaVu Sans", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"}
    plt.rcParams.update(opts)
    fig = plt.figure(figsize=(12.8, 13.3))
    grid = fig.add_gridspec(6, 6, left=.087, right=.974, top=.90, bottom=.10,
                            wspace=.10, hspace=.10)
    low = np.min([x.mean(0)-3.5*x.std(0) for x in samples], axis=0)
    high = np.max([x.mean(0)+3.5*x.std(0) for x in samples], axis=0)
    # Include all retained samples and a margin for the kernel before
    # calculating density thresholds. Crop the plot only after integration.
    edges = np.linspace(np.min([x.min(0)-x.std(0)*1.2 for x in samples], axis=0),
                        np.max([x.max(0)+x.std(0)*1.2 for x in samples], axis=0), 235).T
    mids = (edges[:, 1:]+edges[:, :-1])*.5
    for i in range(6):
        for j in range(i+1):
            ax = fig.add_subplot(grid[i, j])
            for m, v in enumerate(samples):
                col = COLORS[m]
                style = "-" if m == 0 else (0, (4, 2))
                if i == j:
                    hist, _ = np.histogram(v[:, i], edges[i], density=True)
                    s = .18*np.std(v[:, i])/(edges[i, 1]-edges[i, 0])
                    p = gaussian_filter1d(hist, s)
                    ax.plot(mids[i], p, color=col, lw=1.65, ls=style)
                    ax.fill_between(mids[i], p, color=col, alpha=.095)
                else:
                    p, levels = density(v[:, j], v[:, i], edges[j], edges[i])
                    if m == 0:
                        ax.contourf(mids[j], mids[i], p, [*levels, p.max()+1.],
                                    colors=["#d9eceb", "#9cd1ce"], antialiased=True)
                    ax.contour(mids[j], mids[i], p, levels, colors=[col],
                               linestyles=[style], linewidths=[1.1, 1.45])
            ax.set_xlim(low[j], high[j])
            if i != j:
                ax.set_ylim(low[i], high[i])
            else:
                ax.set_ylim(bottom=0.)
                ax.spines["left"].set_visible(False)
            for axis, active, label in ((ax.xaxis, i == 5, LABELS[j]),
                                         (ax.yaxis, j == 0 and i != j, LABELS[i])):
                if active:
                    axis.set_major_locator(MaxNLocator(3, prune="both", steps=[1, 2, 2.5, 5, 10]))
                    axis.set_major_formatter(ScalarFormatter(useOffset=False))
                    axis.set_label_text(label)
                    axis.labelpad = 6
                else:
                    axis.set_ticks([])
            ax.tick_params(length=3, labelsize=9)
    fig.text(.085, .952, r"Planck 2018    /    Flat $\Lambda$CDM", size=23, weight="bold")
    fig.text(.087, .925, "Full Plik TTTEEE   +   Commander TT   +   SimAll EE"
             "      /      Lensed spectra without lensing reconstruction", size=11.5, color=MUTED)
    status = "INTERIM SAMPLE" if draft else "CHAIN COMPARISON" if second else "POSTERIOR SAMPLE"
    fig.text(.971, .957, status, size=10.5, ha="right", weight="bold", color=COLORS[int(draft)])
    fig.add_artist(Line2D([.087, .973], [.912, .912], transform=fig.transFigure, color=LINE))
    left = .547
    for m, r in enumerate(records):
        y = .889-.058*m
        method, details = legend(r["run"])
        diag = r["cosmology"]
        fig.add_artist(Line2D([left, left+.038], [y+.005, y+.005], transform=fig.transFigure,
                              color=COLORS[m], lw=2.6, ls="-" if not m else (0, (4, 2))))
        fig.text(left+.048, y, method, color=COLORS[m], size=11.5, weight="bold")
        if details:
            fig.text(left+.048, y-.0165, details, color=COLORS[m], size=9.6)
        count = f"{r['run']['chains']} × {r['kept_per_chain']:,} kept"
        fig.text(.966, y, count, color=MUTED, ha="right", size=10.5)
        fig.text(left+.048, y-(.033 if details else .017), r"Max $\hat R$ "+f"{diag['max_rhat']:.3f}"
                 +f"      Min ESS   {diag['min_ess_bulk']:.0f} bulk   /   {diag['min_ess_tail']:.0f} tail",
                 size=10, color=MUTED)
    fig.text(left, .767, "Marginal means and standard deviations", weight="bold", size=12.5)
    for i, name in enumerate(records[0]["names"][:6]):
        y = .734-i*.026
        fig.add_artist(Line2D([left, .968], [y+.019, y+.019], transform=fig.transFigure,
                              color=LINE, lw=.7))
        fig.text(left, y, LABELS[i], size=12)
        for m, r in enumerate(records):
            v = r["parameters"][name]
            n = DECIMALS[i]
            txt = f"{v['mean']*SCALE[i]:.{n}f}  ±  {v['sd']*SCALE[i]:.{n}f}"
            fig.text(.811+.155*m, y+.001, txt, color=COLORS[m], ha="right", size=11)
    fig.text(.087, .035, "Contours enclose 68% and 95% of the smoothed marginal density. "
             "Estimates and diagnostics use unsmoothed draws.", color=MUTED, size=10.5)
    fig.text(.087, .018, "The prior on h is uniform. "
             "The analysis integrates over 21 foreground and calibration parameters.",
             color=MUTED, size=10.5)
    for ext in (".png", ".pdf"):
        fig.savefig(filename.with_suffix(ext), dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="Path prefix for the diagnose.py JSON and NPZ")
    parser.add_argument("--second", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    plot(args.first, args.second, args.out, args.draft)
