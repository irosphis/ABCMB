"""Check staged and direct lensed skies with the CPU Cobaya/clipy process."""

import argparse
import json
from pathlib import Path

import numpy as np
from control import (
    LIKES,
    LIMITS,
    NAMES,
    SPEC,
    check_model,
    config,
    get_model,
    score_supplied,
)


def normalization():
    """Parameter-independent terms omitted by the sampler, including the SZ relation."""
    value = -np.log(3.0 * np.sqrt(2.0 * np.pi))
    for lo, hi in LIMITS:
        value -= np.log(hi - lo)
    for setting in SPEC.values():
        if "prior" not in setting:
            continue
        prior = setting["prior"]
        if prior["dist"] == "norm":
            value -= np.log(prior["scale"] * np.sqrt(2.0 * np.pi))
        elif prior["dist"] == "uniform":
            value -= np.log(prior["max"] - prior["min"])
        else:
            raise ValueError("Unsupported prior")
    return value


def check(model, tables):
    """Read original physical positions of each proposal, including rejected drifts."""
    constant = normalization()
    tested = 0
    results = {}
    for path in tables:
        with np.load(path, allow_pickle=False) as a:
            x = a["trial" if "trial" in a else "rows" if "rows" in a else "x"]
            cube = a["c"]
            # The saved endpoint is the proposed state, including on rejection.
            if path.name.startswith("spectra_") and "raw" in a:
                if "parts" in a or "trial" in a or "rows" in a:
                    raise ValueError(f"Ambiguous proposal fields in {path.name}")
                parts = a["raw"]
            else:
                parts = a["parts"]
        leading = x.shape[:-1]
        if (
            x.shape[-1] != len(NAMES)
            or cube.shape != (*leading, 4, 2509)
            or parts.shape != (*leading, 4)
        ):
            raise ValueError(f"Physical layout mismatch in {path.name}")
        if np.any(cube[..., :2]) or not all(np.isfinite(f).all() for f in (x, cube, parts)):
            raise ValueError(f"Invalid C-ell or coordinates in {path.name}")
        delta = []
        for idx in np.ndindex(leading):
            prior = model.logprior(dict(zip(NAMES, x[idx], strict=True)))
            terms = score_supplied(model, x[idx], cube[idx])
            delta.append(np.r_[terms, prior - constant] - parts[idx])
        err = np.asarray(delta)
        if not np.isfinite(err).all():
            raise ArithmeticError(path.name)
        tested += len(err)
        label = path.parent.name + "/" + path.name
        if label in results:
            raise ValueError(f"Duplicate table {label}")
        results[label] = dict(n=len(err), max_abs=np.max(abs(err), axis=0).tolist())
    if not tested:
        raise ValueError("Expected at least one projected sky")
    return dict(
        count=tested,
        components=[*LIKES, "prior"],
        files=results,
        max_abs=np.max([v["max_abs"] for v in results.values()], axis=0).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("tables", type=Path, nargs="+")
    args = p.parse_args()
    reference = get_model(config(args.data))
    check_model(reference)
    report = check(reference, args.tables)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Verified rows and component errors", report["count"], report["max_abs"])
    if max(report["max_abs"]) > 1.0e-8:
        raise ArithmeticError("Investigate the saved spectra before interpreting this comparison")
