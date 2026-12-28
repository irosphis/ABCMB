"""Compare ten archived spectra using the same Planck data and CLASS references."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from summarize_combined import load, read, variants
from target import build_target

HERE = Path(__file__).resolve().parent


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def distances(score, base, other, loglik):
    """Measure each spectral difference alone in the full Plik metric.

    The two opposite displacements cancel the term linear in the residual
    against the data. Only high multipoles change in this diagnostic.
    """
    out = {}
    for label, index in (("TT", [0]), ("EE", [1]), ("TE", [3]), ("all", [0, 1, 3])):
        d = np.zeros_like(base)
        d[:, index, 30:] = (other - base)[:, index, 30:]
        squared = 2*loglik[:, 0] - score(base+d)[:, 0] - score(base-d)[:, 0]
        assert np.all(squared >= -1e-8)
        out[label] = np.sqrt(np.maximum(0, squared))
    return out


def compare(root, data):
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    cfg = read(root / "abcmb")
    x, cubes = load(root, variants(cfg)[0])
    spec = json.loads((HERE.parents[1] / "nuisance.json").read_text())
    evaluate = build_target(data, spec)[3]
    archived = json.loads((HERE / "chord.json").read_text())
    checks = {(r["first"], r["second"]): r for r in archived["errors"]}

    def score(cube):
        values = np.asarray(evaluate(x, cube))
        assert values.shape == (10, 4) and np.isfinite(values).all()
        return values

    # Five batches of two. No independence assumption for positions or pairs.
    i, j = np.triu_indices(len(x), k=1)
    same = i % 2 == j % 2
    report = {}
    for ref in ("tight", "refined"):
        baseline = score(cubes[ref])
        result, pair_errors, norms = {}, {}, {}
        for name in ("host_fp32", "disco"):
            delta = score(cubes[name]) - baseline
            np.testing.assert_array_equal(delta[:, 3], 0.)
            error = np.sum(delta[:, :3], axis=1)
            pair_errors[name] = np.abs(error[i] - error[j])
            norms[name] = distances(score, cubes[ref], cubes[name], baseline)
            # The archived result used a midpoint instead of extrapolation.
            check = checks[name, ref]
            np.testing.assert_allclose(error, check["planck_delta"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(norms[name]["all"], check["plik_distance"], atol=1e-8, rtol=0)
            result[name] = dict(
                centered_rms=float(np.std(error)),
                component_std=dict(zip(("plik", "commander", "simall"),
                                       np.std(delta[:, :3], axis=0).tolist(), strict=True)),
                plik_rms={k: rms(v) for k, v in norms[name].items()},
                plik_norm={k: v.tolist() for k, v in norms[name].items()},
                pair_rms=rms(pair_errors[name]),
                same_chain_pair_rms=rms(pair_errors[name][same]),
                leave_one_batch_out_std=[float(np.std(np.delete(error.reshape(5, 2), n, axis=0)))
                                         for n in range(5)],
            )
        closer = pair_errors["host_fp32"] < pair_errors["disco"]
        result["abcmb_smaller"] = dict(
            pairs=[int(closer.sum()), len(i)],
            same_chain_pairs=[int(closer[same].sum()), int(same.sum())],
            plik={k: int(np.sum(v < norms["disco"][k])) for k, v in norms["host_fp32"].items()},
        )
        report[ref] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.root, args.data)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
