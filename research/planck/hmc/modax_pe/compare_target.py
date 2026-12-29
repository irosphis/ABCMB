"""Connect the solver comparison to an independently refined CLASS likelihood reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from forward.class_anchor import TIGHT
from reference.compare_resolution import class_run, meta, rows
from reference.paired_endpoints import contrast

from .compare_disco import records
from .paired import add_bands


def spectral_residuals(a, b):
    """Use absolute TE errors and a positive TT/EE envelope at TE roots."""
    ell = np.arange(2509)
    scale = ell * (ell + 1) / (2 * np.pi)
    out = {}
    for lo, hi in (
        (2, 29),
        (30, 199),
        (200, 599),
        (600, 999),
        (1000, 1499),
        (1500, 1999),
        (2000, 2508),
    ):
        use = slice(lo, hi + 1)
        x, y = a[..., use], b[..., use]
        residual = (y - x) * scale[use]
        envelope = np.sqrt(x[..., 0, :] * x[..., 1, :])
        if np.any(envelope <= 0):
            raise ArithmeticError("Expected positive lensed TT and EE")
        ratio = (y[..., 3, :] - x[..., 3, :]) / envelope
        out[f"{lo}_{hi}"] = dict(
            max_abs_Dl_uK2=np.max(abs(residual), axis=(0, 1, 3)).tolist(),
            rms_Dl_uK2=np.sqrt(np.mean(residual**2, axis=(0, 1, 3))).tolist(),
            max_abs_TE_over_sqrt_TT_EE=float(abs(ratio).max()),
            rms_TE_over_sqrt_TT_EE=float(np.sqrt(np.mean(ratio**2))),
        )
    return out


def run(control, tight, out, data, single=True):
    cfg = meta(control)
    names = cfg["names"]
    folder = out / "forcesdouble"
    header = json.loads((folder / "summary.json").read_text())
    ids = header["rounds"]
    if ids != list(range(528, 2049, 16)) or cfg["chains"] != 4:
        raise ValueError("Expected the 384 positions from the original independent chains")
    x, c, old, origin, digest = rows(control, ids, ("x", "c", "cobaya", "abcmb"))
    refined, terms, cost = class_run(tight, "tight", TIGHT, cfg, ids, digest, x, old[..., 3])
    source = origin[..., :3]
    skies = {"CLASS": refined}
    values = {"CLASS": terms - source}
    methods = {"ABCMB": (folder, "full"), "DISCO": (out / "disco", "dual")}
    if single:
        methods["single"] = (out / "forcessingle", "mixed")
    for k, (base, tag) in methods.items():
        log = json.loads((base / "summary.json").read_text())
        if log["rounds"] != ids or log["names"] != names or log["lens_reconstruction"]:
            raise ValueError("Mismatched data, coordinates or priors")
        saved = records(
            base,
            [f"{tag}_{i:03d}" for i in range(len(ids) // 2)],
            ["rows", "recorded", "c", "parts"],
        )
        np.testing.assert_array_equal(saved["rows"].reshape(x.shape), x)
        np.testing.assert_array_equal(saved["recorded"].reshape(source.shape), source)
        parts = saved["parts"].reshape(origin.shape)
        np.testing.assert_allclose(parts[..., 3], origin[..., 3], atol=1e-9, rtol=0)
        skies[k] = saved["c"].reshape(c.shape)
        values[k] = parts[..., :3] - source
    diffs = {}
    for k in methods:
        key = k + "_to_CLASS"
        rec = diffs[key] = contrast(x, values[k], values["CLASS"], names)
        rec["spectra"] = spectral_residuals(refined, skies[k])
        rec["smooth_centered_rms"] = float(
            np.std((terms - source - values[k])[..., :2].sum(axis=-1))
        )
    if data is not None:
        add_bands(data, names, ids, x, skies, values, diffs)
    return dict(
        names=names,
        rows=len(ids) * 4,
        source_sha256=digest,
        CLASS_seconds=cost,
        settings=meta(tight)["theory"],
        comparisons=diffs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "tight", "out", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--double-only", action="store_true")
    a = p.parse_args()
    result = run(a.control, a.tight, a.out, a.data, not a.double_only)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, item in result["comparisons"].items():
        print(
            name,
            item["centered_rms"],
            item["changed_simall"],
            item["parameters"]["ns"]["shift_in_sd"],
        )
