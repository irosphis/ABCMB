"""Generate dense, unlensed CLASS spectra for an independent multipole interpolation test."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from forward.class_anchor import SETTINGS, TIGHT


def select(archive):
    """Take eight stratified Hubble ranks from the same 768-row physical input."""
    with np.load(archive, allow_pickle=False) as f:
        x = f["rows"].reshape(768, 27)
        if not np.array_equal(f["ids"], np.arange(129, 506, 8)) or not np.isfinite(x).all():
            raise ValueError("Expected the 48 x 16 physical posterior fixture")
    ids = np.argsort(x[:, 2], kind="stable")[48::96]
    return ids, x[ids, :6]


def settings():
    fixed = {
        k: v
        for k, v in SETTINGS.items()
        if k not in {"lensing", "accurate_lensing", "delta_l_max", "format", "overwrite_root"}
    }
    return {**fixed, **TIGHT, "output": "tCl,pCl", "l_max_scalars": 3770, "l_linstep": 5}


def run(archive, output):
    import classy

    output.mkdir(exist_ok=False)
    fixed = settings()
    ids, x = select(archive)
    meta = dict(
        classy=classy.__version__,
        settings=fixed,
        cpus=os.environ.get("OMP_NUM_THREADS"),
        order=["tt", "te", "ee"],
        ids=ids.tolist(),
        stage="unlensed",
        seconds=[],
    )
    for i, (wb, wc, h, tau, amplitude, tilt) in enumerate(x):
        model = classy.Class()
        start = time.perf_counter()
        try:
            model.set(
                dict(
                    fixed,
                    omega_b=wb,
                    omega_cdm=wc,
                    h=h,
                    tau_reio=tau,
                    A_s=1.0e-10 * np.exp(amplitude),
                    n_s=tilt,
                )
            )
            model.compute()
            raw = model.raw_cl(3770)
            c = np.stack([raw[key] for key in meta["order"]])
            if c.shape != (3, 3771) or not np.isfinite(c).all():
                raise ArithmeticError("Invalid CLASS power spectra")
            np.savez(output / f"row_{i}.npz", x=x[i], c=c)
        finally:
            model.struct_cleanup()
            model.empty()
        meta["seconds"].append(time.perf_counter() - start)
        (output / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        print("Dense unlensed CLASS", i + 1, len(x), round(meta["seconds"][-1], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archive, args.output)
