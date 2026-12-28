"""Check where forward spectra differ in the full Gaussian high-ell likelihood."""

import argparse
import json
from pathlib import Path
import sys

import jax
import numpy as np

from common import fixture
from compare import load
from score import make_force
from target import build_target

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "grid"))
from force_split import plik_split  # noqa: E402


def run(abcmb, disco, data):
    spec = json.loads((HERE.parent / "nuisance.json").read_text())
    evaluate = make_force(build_target(data, spec)[3])
    x = fixture().reshape(10, 27)

    def score(c):
        evaluations = [evaluate(x[i:i+2], c[i:i+2]) for i in range(0, len(x), 2)]
        parts, _, gc = map(np.concatenate, zip(*evaluations, strict=True))
        return dict(x=x, c=c, parts=parts), gc

    base, g0 = score(load(abcmb, "fp64"))
    ref, g1 = score(load(disco, "pair"))
    result = plik_split(ref, base, g1, g0, evaluate)
    for key in ("delta_by_spectrum", "delta_by_band"):
        values = np.array(result[key])
        result["rms_" + key] = np.sqrt(np.mean(values**2, axis=0)).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("abcmb", type=Path)
    parser.add_argument("disco", type=Path)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    assert jax.default_backend() == "cpu"
    result = run(options.abcmb, options.disco, options.data)
    options.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
