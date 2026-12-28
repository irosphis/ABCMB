"""Compare the forward workload and score each spectrum with one Planck target."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from common import fixture
from target import build_target


def read(path):
    return json.loads((path / "summary.json").read_text())


def load(directory, label):
    spectra = []
    for i in range(5):
        with np.load(directory / f"{label}_{i}.npz") as f:
            spectra.append(f["c"])
    cube = np.concatenate(spectra)
    assert cube.shape == (10, 4, 2509) and np.isfinite(cube).all()
    return cube


def times(rows):
    assert len(rows) == 5
    return dict(first=rows[0], warm=rows[1:], means={
        key: float(np.mean([r[key] for r in rows[1:]])) for key in rows[0]})


def compare(root, data, paired):
    here = Path(__file__).resolve()
    spec = json.loads((here.parents[2] / "nuisance.json").read_text())
    _, _, _, score, _ = build_target(data, spec)
    ref = root / "abcmb"
    cfg = read(ref)
    assert cfg["jax"] == "0.8.1"
    with np.load(ref / "inputs.npz") as z:
        x = z["rows"]
        np.testing.assert_array_equal(x, fixture())
        actual = x[:, :, :6].copy()
        actual[:, :, 3] = z["z_reion"]
    result = dict(device=cfg["device"], abcmb_jax=cfg["jax"], abcmb=times(cfg["batches"]),
                  modes={}, reference_inputs=actual.tolist())
    labels = ["fp64", "mixed", "fp32"]
    if paired:
        pair, trial = paired / "abcmb", paired / "disco"
        check, other = read(pair), read(trial)
        assert check["device"] == other["device"] == cfg["device"]
        assert check["jax"] == cfg["jax"] and other["jax"] == "0.10.2"
        with np.load(pair / "inputs.npz") as z:
            np.testing.assert_array_equal(x, z["rows"])
            np.testing.assert_allclose(actual[:, :, 3], z["z_reion"], rtol=0, atol=1e-10)
        for i in range(5):
            with np.load(trial / f"pair_{i}.npz") as z:
                np.testing.assert_array_equal(actual[i], z["input"])
        result.update(discordant_fp64_entries=int(np.count_nonzero(load(ref, "fp64") != load(pair, "fp64"))),
                      paired_abcmb=times(check["batches"]), disco=times(other["batches"]),
                      disco_jax=other["jax"])
        base = result["paired_abcmb"]["means"]["total_s"]
        reference = result["disco"]["means"]
        result["abcmb_over_disco_fused"] = base / reference["fused_s"]
        result["abcmb_over_disco_staged"] = base / (reference["ode_s"] + reference["projection_s"])
        labels.extend(("paired", "disco"))
    if "host" in cfg:
        labels.append("host")
    for label in labels:
        if label == "disco":
            cube = load(trial, "pair")
            control, initial = paired_control
        elif label == "paired":
            cube = load(pair, "fp64")
        else:
            cube = load(ref, label)
            if label != "fp64":
                control, initial = original
        parts = np.asarray(jax.jit(score)(jnp.asarray(x.reshape(10, 27)), jnp.asarray(cube)))
        assert np.isfinite(parts).all()
        if label == "fp64":
            original = control, initial = cube, parts
        if label == "paired":
            paired_control = cube, parts
        delta = (parts - initial)[:, :3]
        difference = delta.sum(axis=1)
        row = dict(max_abs_parts=np.max(abs(delta), axis=0).tolist(),
                   planck_delta=difference.tolist(),
                   max_abs_planck=float(abs(difference).max()),
                   centered_rms=float(np.std(difference)),
                   max_abs_TE_uK2=float(abs(cube[:, 3] - control[:, 3]).max()),
                   peak_normalized=(abs(cube - control).max(axis=-1) /
                                    abs(control).max(axis=-1)).max(axis=0).tolist())
        if label in ("mixed", "fp32", "host"):
            row["timing"] = times(cfg[label])
        result["modes"][label] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--paired", type=Path, help="Same-device ABCMB and DISCO reference run")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.root, args.data, args.paired), indent=2, allow_nan=False) + "\n")
