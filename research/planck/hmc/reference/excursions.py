"""Measure residence times and transitions in fixed optical-depth intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from diagnostics import ess


def intervals(flag):
    """Half-open runs, including those censored by either edge."""
    delta = np.diff(np.r_[0, flag, 0].astype(int))
    return np.flatnonzero(delta > 0), np.flatnonzero(delta < 0)


def region(tau, mask, discard):
    records = []
    for j in range(tau.shape[1]):
        a, b = intervals(mask[:, j])
        spans = b-a
        longest = None
        if len(spans):
            k = int(spans.argmax())
            longest = dict(first=int(discard+1+a[k]), last=int(discard+b[k]),
                           length=int(spans[k]), censored=bool(a[k] == 0 or b[k] == len(tau)))
        records.append(dict(count=int(mask[:, j].sum()), visits=len(spans),
                            exits=int(np.count_nonzero(b < len(tau))), longest=longest))
    count = int(mask.sum())
    draws = mask.T.astype(float).reshape(tau.shape[1]*2, -1)
    effective = float(ess(draws)) if 0 < count < mask.size else None
    uncertainty = float(draws.std(ddof=1)/np.sqrt(effective)) if effective else None
    # Condition on the origin, retaining zero-length moves from rejections.
    initial = mask[:-1]
    jumps = np.diff(tau, axis=0)[initial]
    jump = dict(count=len(jumps))
    if len(jumps):
        jump.update(mean_squared=float((jumps**2).mean()),
                    no_change=float((jumps == 0).mean()),
                    exit_fraction=float((~mask[1:][initial]).mean()))
    return dict(count=count, probability=float(mask.mean()), indicator_ess=effective,
                probability_mcse=uncertainty, by_chain=records, subsequent_moves=jump)


def summarize(prefix):
    meta = json.loads(prefix.with_suffix(".json").read_text())
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as data:
        index = data["names"].tolist().index("tau")
        tau = data["x"][:, :, index]
    n, m = tau.shape
    if (n, m) != (meta["kept_per_chain"], meta["run"]["chains"]) or n % 4:
        raise ValueError("Expected post-discard round and chain axes from diagnose.py")
    if not np.isfinite(tau).all():
        raise ArithmeticError("Nonfinite optical depth")
    discard = meta["discarded_per_chain"]
    masks = {"below_039": tau < .039, "middle": (tau > .048) & (tau < .059),
             "above_070": tau > .070, "all": np.ones_like(tau, dtype=bool)}
    return dict(source=meta["run"]["source"], discarded=discard, rounds=n, chains=m,
                regions={k: region(tau, v, discard) for k, v in masks.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="Saved JSON and NPZ path prefix")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    result = summarize(options.prefix)
    options.out.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    for name, item in result["regions"].items():
        print(name, item["count"], item["indicator_ess"], item["subsequent_moves"])
