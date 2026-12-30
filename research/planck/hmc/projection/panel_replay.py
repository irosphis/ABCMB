"""Reconstruct an unlensed transfer comparison using the CUDA source on a CPU."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from . import debye_pair
from .panels import PANELS, UNIT


def evaluate(input_path):
    from .test_inverse_radial import kernel

    with np.load(input_path, allow_pickle=False) as archive:
        fields, chi, k, specs, table = [
            np.ascontiguousarray(archive[name]) for name in ("fields", "chi", "k", "spec", "tab")
        ]
    nb, nc, nt, nk = fields.shape
    nl = len(specs)
    if (
        nc != 4
        or chi.shape != (nb, nt)
        or k.shape != (nk,)
        or specs.shape != (nl, 8)
        or table.shape[:2] != (nl, 3)
        or table.ndim != 3
        or table.shape[2] < 4
        or np.any(chi <= 0)
        or np.any(np.diff(chi) >= 0)
        or np.any(k <= 0)
        or any(
            v.dtype != np.float64 or not np.isfinite(v).all()
            for v in (fields, chi, k, specs, table)
        )
    ):
        raise ValueError("Invalid radial inputs")
    distances = np.concatenate((chi, 1 / chi))
    amplitude, index, pivot = 2.1e-9, 0.965, 0.05

    def power(transfers):
        tt, ee = transfers.transpose(1, 0, 2, 3)
        weight = 4 * np.pi * amplitude * (k / pivot) ** (index - 1) / k * (2.7255e6) ** 2
        cells = weight * np.stack((tt * tt, ee * ee, tt * ee))
        ell = specs[:, 0]
        return np.trapezoid(cells, k, axis=-1) * (ell * (ell + 1) / (2 * np.pi))

    with tempfile.TemporaryDirectory() as tmp:

        def run(tag, nodes):
            call = kernel(Path(tmp), tag, 1)
            out = np.full((nb, 2, nl, nk), np.nan)
            call(
                fields,
                chi if tag == "packed64" else distances,
                k,
                specs,
                table,
                nodes,
                out,
                nb,
                nk,
                nt,
                nl,
                table.shape[-1],
            )
            if not np.isfinite(out).all():
                raise ArithmeticError("Invalid transfer")
            return out

        ref = run("packed64", np.ascontiguousarray(debye_pair.pack(debye_pair.coefficients(specs))))
        nodes = debye_pair.coefficients(specs, UNIT)
        stats = {
            "cosmologies": nb,
            "times": nt,
            "waves": nk,
            "multipoles": nl,
            "entries": ref.size,
            "min_chi": float(chi.min()),
            "max_x": float(chi.max() * k.max()),
            "A_s": amplitude,
            "n_s": index,
            "pivot": pivot,
        }
        for tag, panel in PANELS.items():
            words = panel.encode(nodes)
            y = run(tag, words)
            stats[tag] = {
                "bytes": words.nbytes,
                "max_abs": float(abs(ref - y).max()),
                "rel_L2": float(np.linalg.norm(ref - y) / np.linalg.norm(ref)),
                "unlensed_delta_Dl": np.max(abs(power(y) - power(ref)), axis=(1, 2)).tolist(),
            }
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.inputs), indent=2, allow_nan=False) + "\n")
