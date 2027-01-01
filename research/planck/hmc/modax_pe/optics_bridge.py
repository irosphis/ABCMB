"""Resolve solver and reference-resolution contributions on identical Planck positions."""

from pathlib import Path
from argparse import ArgumentParser
import json

import numpy as np

from reference.paired_endpoints import contrast
from reference.samples import NAMES
from .optics_record import contrast as compact


def load(rows):
    fields = []
    for p, names in rows:
        with np.load(p, allow_pickle=False) as f:
            fields.append([f[k] for k in names])
    return [np.concatenate(a).reshape(36, 32, -1) for a in zip(*fields, strict=True)]


def report(original, tight, runs):
    def files(path, keys):
        return [(path / f"row_{i:06d}.npz", keys) for i in range(97, 378, 8)]

    x, proposal, base = load(files(original, ("x", "abcmb", "cobaya")))
    y, ref = load(files(tight, ("x", "cobaya")))
    np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(base[..., 3], ref[..., 3], atol=1e-9, rtol=0)
    if x.shape != (36, 32, 27) or len(NAMES) != 27:
        raise ValueError("Unexpected paired data")
    scores = dict(base=base, tight=ref)
    for name, path in runs.items():
        y, before, p = load(
            [(path / f"{name}_{i:03d}.npz", ("rows", "recorded", "parts")) for i in range(72)]
        )
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(before, proposal)
        np.testing.assert_allclose(p[..., 3], proposal[..., 3], rtol=0, atol=1.0e-9)
        scores[name] = p
    offsets = {k: (p - proposal)[..., :3] for k, p in scores.items()}
    pairs = [("base", "tight")]
    pairs.extend((k, other) for k in runs for other in ("base", "tight"))
    shifts = {a + "_to_" + b: compact(contrast(x, offsets[a], offsets[b], NAMES)) for a, b in pairs}
    for name in runs:

        def vector(k):
            return np.array([r["shift_in_sd"] for r in shifts[k]["shifts"].values()])

        np.testing.assert_allclose(
            vector(name + "_to_tight"),
            vector(name + "_to_base") + vector("base_to_tight"),
            rtol=0,
            atol=1e-10,
        )
    return dict(positions=1152, rounds=36, chains=32, comparisons=shifts)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("tight", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("cases", nargs="+", help="Method=folder with all 72 groups")
    a = p.parse_args()
    cases = {k: Path(v) for k, v in (s.split("=", 1) for s in a.cases)}
    if len(cases) != len(a.cases) or any(k in ("base", "tight") for k in cases):
        raise ValueError("Require one directory per distinct ABCMB method")
    data = report(a.original, a.tight, cases)
    a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for k, s in data["comparisons"].items():
        r = s["shifts"]["ns"]
        print(
            k,
            "RMS %.5f, tilt %.5f +/- %.5f SD"
            % (s["centered_rms"], r["shift_in_sd"], r["mcse_in_sd"]),
        )
