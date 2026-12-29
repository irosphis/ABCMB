"""Measure numerical CLASS shifts using the same retained FP64 HMC positions."""

import argparse
import json
from pathlib import Path

import numpy as np
from forward.class_anchor import TIGHT
from modax_pe.paired import add_bands
from reference.compare_resolution import class_run, meta, rows
from reference.paired_endpoints import contrast
from reference.samples import NAMES, read_json


def analyze(control, tight=None, bands_data=None):
    base = meta(control)
    data = read_json(control / "summary.json")
    for k in (
        "seed",
        "stream_sha256",
        "names",
        "chains",
        "first",
        "stride",
        "theory",
        "components",
    ):
        if data[k] != base[k]:
            raise ValueError(f"Paired stream metadata disagrees at {k}")
    n = data["used_per_chain"]
    if base["names"] != NAMES or n != len(list(control.glob("row_*.npz"))):
        raise ValueError("Use every retained round of the paired stream")
    ids = np.arange(n) * base["stride"] + base["first"]
    x, c, f, a, d, digest = rows(control, ids, ("x", "c", "cobaya", "sky", "abcmb"))
    if (
        x.shape != (n, base["chains"], 27)
        or c.shape != a.shape
        or c.shape != (*x.shape[:2], 4, 2509)
    ):
        raise ValueError("Retained positions and spectra do not match")
    np.testing.assert_allclose(
        f[..., 3] - d[..., 3], data["prior_normalization"], atol=1e-9, rtol=0
    )
    sky = dict(abcmb=a, base=c)
    terms = dict(abcmb=np.zeros_like(d[..., :3]), base=f[..., :3] - d[..., :3])
    changes = [("abcmb", "base")]
    timing = dict(base_worker_s=data["measured_class_s"])
    if tight is not None:
        other, v, run = class_run(tight, "tight", TIGHT, base, ids, digest, x, f[..., 3])
        timing.update(tight=run)
        sky["tight"] = other
        terms["tight"] = v - d[..., :3]
        changes.extend([("base", "tight"), ("abcmb", "tight")])
    stats = {
        f"{left}_to_{right}": contrast(x, terms[left], terms[right], NAMES)
        for left, right in changes
    }
    for name, ref in data["parameters"].items():
        shift = stats["abcmb_to_base"]["parameters"][name]
        np.testing.assert_allclose(shift["shift_in_sd"], ref["shift_in_sd"], atol=1e-10, rtol=0)
        if tight is not None:
            expected = (
                shift["shift_in_sd"] + stats["base_to_tight"]["parameters"][name]["shift_in_sd"]
            )
            got = stats["abcmb_to_tight"]["parameters"][name]["shift_in_sd"]
            np.testing.assert_allclose(got, expected, atol=1e-10, rtol=0)
    if bands_data:
        add_bands(bands_data, NAMES, ids, x, sky, terms, stats)
    return dict(
        seed=base["seed"],
        stream_sha256=base["stream_sha256"],
        source_sha256=digest,
        first=int(ids[0]),
        last=int(ids[-1]),
        stride=base["stride"],
        chains=base["chains"],
        rounds=n,
        names=NAMES,
        positions=n * base["chains"],
        timings=timing,
        comparisons=stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tight", type=Path)
    parser.add_argument("--bands-data", type=Path)
    args = parser.parse_args()
    result = analyze(args.control, args.tight, args.bands_data)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k, v in result["comparisons"].items():
        print(k, v["centered_rms"], v["changed_simall"], v["parameters"]["ns"]["shift_in_sd"])
