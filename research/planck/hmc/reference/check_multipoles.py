"""Measure interpolation errors where CLASS supplies the independent dense raw power."""

import argparse
import json
from pathlib import Path

import numpy as np

from projection.multipoles import matrix
from .raw_multipoles import select, settings


def residuals(raw, predicted, ell):
    """The input order is TT, TE, EE. Avoid pointwise division by TE."""
    t, _, e = raw.transpose(1, 0, 2)
    if not (np.all(t > 0) and np.all(e > 0)):
        raise ValueError("Invalid reference auto spectrum")
    scale = np.stack([t, np.sqrt(t * e), e], axis=1)
    delta = predicted - raw
    ratios = delta / scale
    change = delta * ((2.7255e6) ** 2 * ell * (ell + 1) / (2 * np.pi))
    metrics = {}
    for name, use in (("output", ell <= 2508), ("lensing_extension", ell > 2508)):
        metrics[name] = {
            field: dict(
                max_abs_dl=float(abs(change[:, j, use]).max()),
                rms_dl=float(np.sqrt(np.mean(change[:, j, use] ** 2))),
                max_normalized=float(abs(ratios[:, j, use]).max()),
                rms_normalized=float(np.sqrt(np.mean(ratios[:, j, use] ** 2))),
            )
            for j, field in enumerate(("TT", "TE", "EE"))
        }
    return metrics


def analyze(archive, folder, nodes):
    meta = json.loads((folder / "summary.json").read_text())
    ids, x = select(archive)
    if (
        meta["settings"] != settings()
        or meta["order"] != ["tt", "te", "ee"]
        or len(meta["seconds"]) != len(x)
    ):
        raise ValueError("Incompatible reference inputs")
    np.testing.assert_array_equal(ids, meta["ids"])
    cubes = []
    for i, point in enumerate(x):
        with np.load(folder / f"row_{i}.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(point, f["x"])
            cubes.append(f["c"])
    power = np.stack(cubes)
    if power.shape != (8, 3, 3771) or not np.isfinite(power).all():
        raise ValueError("Missing unlensed multipoles")
    if nodes.shape != (130,) or nodes[0] != 2 or nodes[-1] != 3770:
        raise ValueError("Use the physical ABCMB transfer nodes")
    ell = np.arange(2, 3763)
    # Report errors only between nodes, including the low-ell region.
    use = ~np.isin(ell, nodes)
    values = power[:, :, nodes]
    out = dict(
        input=meta, points=x.tolist(), nodes=nodes.tolist(), unsampled=int(use.sum()), spectra={}
    )
    for degree in (3, 5, 7):
        for dl in (False, True):
            weights = matrix(nodes, ell, degree=degree, dl=dl)
            prediction = values @ weights.T
            np.testing.assert_allclose(
                prediction[:, :, ~use], power[:, :, ell[~use]], rtol=1e-12, atol=1e-30
            )
            tag = f"{degree}-{'Dl' if dl else 'Cl'}"
            out["spectra"][tag] = dict(
                max_abs_row_sum=float(abs(weights).sum(axis=1).max()),
                **residuals(power[:, :, ell[use]], prediction[:, :, use], ell[use]),
            )
    return out


if __name__ == "__main__":
    from abcmb.utils import bessel

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "folder", "report"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    nodes = np.asarray(bessel.table_ells(bessel.table_indices(2, 3762)))
    out = analyze(args.archive, args.folder, nodes)
    args.report.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for key, row in out["spectra"].items():
        print(key, [v["rms_dl"] for v in row["output"].values()])
