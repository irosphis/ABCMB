"""Estimate the effect of CLASS integration settings without changing the sampled cosmologies."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from forward.class_anchor import REFINEMENT, TIGHT
from modax_pe.paired import add_bands, read
from reference.paired_endpoints import contrast


def meta(folder):
    return json.loads((folder / "config.json").read_text())


def rows(folder, indices, keys=("x", "c", "cobaya")):
    contents = []
    digest = hashlib.sha256()
    for number in indices:
        p = folder / f"row_{number:06d}.npz"
        digest.update(p.read_bytes())
        with np.load(p, allow_pickle=False) as f:
            contents.append([f[k] for k in keys])
    values = [np.stack(a) for a in zip(*contents, strict=True)]
    if any(not np.isfinite(a).all() for a in values):
        raise ArithmeticError("Nonfinite spectral replay")
    return (*values, digest.hexdigest())


def class_run(folder, level, settings, ref, indices, digest, x, old_prior):
    header = meta(folder)
    for key in ("first", "stride", "names", "components", "chains"):
        if header[key] != ref[key]:
            raise ValueError("Incompatible reference " + key)
    expected = {**ref["theory"]["classy"]["extra_args"], **settings}
    if (
        header["theory"] != {"classy": {"extra_args": expected}}
        or header["level"] != level
        or header["rounds"] != len(indices)
        or header["source_sha256"] != digest
    ):
        raise ValueError("Unexpected CLASS configuration or source")
    raw, sky, parts, elapsed, mem, _ = rows(
        folder, indices, ("x", "c", "cobaya", "elapsed", "peak_KiB")
    )
    np.testing.assert_array_equal(raw, x)
    np.testing.assert_allclose(parts[..., 3], old_prior, rtol=0, atol=1.0e-9)
    if sky.shape != (*x.shape[:2], 4, 2509) or np.any(sky[..., :2]) or np.any(elapsed <= 0):
        raise ValueError("Missing or malformed lensed spectra")
    timings = dict(
        mean_s=float(elapsed.mean()),
        median_s=float(np.median(elapsed)),
        max_worker_peak_MiB=float(mem.max() / 1024),
        worker_seconds=float(elapsed.sum()),
    )
    return sky, parts[..., :3], timings


def analyze(control, modax, refined, tight, bands_data=None):
    config = meta(control)
    log, solved = read(modax)
    if (
        log["names"] != config["names"]
        or log["name"] != "modax"
        or log["ode_precision"] != "double"
    ):
        raise ValueError("Expected the paired FP64 modax calculation")
    if log["rounds"] != list(range(528, 2049, 16)) or config["chains"] != 4:
        raise ValueError("Use all 384 positions in chain order")
    ids = log["rounds"]
    x, base, old, anchor, digest = rows(control, ids, ("x", "c", "cobaya", "abcmb"))
    np.testing.assert_array_equal(x, solved["x"].reshape(x.shape))
    stored = anchor[..., :3]
    np.testing.assert_array_equal(stored, solved["recorded"].reshape(stored.shape))
    common = solved["parts"].reshape(anchor.shape)
    np.testing.assert_allclose(common[..., 3], anchor[..., 3], rtol=0, atol=1.0e-9)
    diff = old[..., 3] - anchor[..., 3]
    np.testing.assert_allclose(diff, diff[0, 0], rtol=0, atol=1.0e-9)
    sky = dict(base=base, modax=solved["c"].reshape(base.shape))
    terms = dict(base=old[..., :3] - stored, modax=common[..., :3] - stored)
    timings = {}
    for folder, level, settings in ((refined, "refined", REFINEMENT), (tight, "tight", TIGHT)):
        s, v, t = class_run(folder, level, settings, config, ids, digest, x, old[..., 3])
        sky[level] = s
        terms[level] = v - stored
        timings[level] = t
    if meta(refined)["versions"] != meta(tight)["versions"]:
        raise ValueError("Grid comparisons must use one CLASS version")
    changes = {}
    for a, b in (
        ("base", "refined"),
        ("refined", "tight"),
        ("base", "tight"),
        ("modax", "base"),
        ("modax", "refined"),
        ("modax", "tight"),
    ):
        d = contrast(x, terms[a], terms[b], config["names"])
        delta = terms[b] - terms[a]
        d["smooth_centered_rms"] = float(delta[..., :2].sum(-1).std())
        changes[f"{a}_to_{b}"] = d
    if bands_data:
        add_bands(bands_data, config["names"], ids, x, sky, terms, changes)

    # Paired shifts must telescope. Monte Carlo errors on these correlated
    # differences do not combine as independent errors.
    def displacements(tag):
        d = changes[tag]["parameters"]
        return np.asarray([d[k]["shift_in_sd"] for k in config["names"]])

    for tag in ("base", "refined"):
        np.testing.assert_allclose(
            displacements("modax_to_" + tag) + displacements(tag + "_to_tight"),
            displacements("modax_to_tight"),
            rtol=0,
            atol=1.0e-10,
        )
    return dict(
        names=config["names"],
        chains=4,
        rounds=len(x),
        indices=ids,
        versions=meta(tight)["versions"],
        settings=dict(
            base=config["theory"]["classy"]["extra_args"],
            refined_patch=REFINEMENT,
            tight_patch=TIGHT,
        ),
        modax_reader=log["evolution"]["variant"],
        modax_projection=log["projection"],
        constant_prior_offset=float(diff[0, 0]),
        times=timings,
        comparisons=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "modax", "refined", "tight", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--bands-data", type=Path)
    args = p.parse_args()
    result = analyze(args.control, args.modax, args.refined, args.tight, args.bands_data)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k, v in result["comparisons"].items():
        tilt = v["parameters"]["ns"]
        print(k, v["centered_rms"], v["changed_simall"], tilt["shift_in_sd"], tilt["mcse_in_sd"])
