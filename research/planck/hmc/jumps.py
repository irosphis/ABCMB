"""Inspect saved proposals. The one-step HMC prefix is a counterfactual, not a chain."""
import argparse
from pathlib import Path
import json
import numpy as np


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def summarize(folder):
    meta = json.loads((folder / "summary.json").read_text())
    if meta["L"] != 2:
        raise ValueError("Need saved two-step HMC proposals")
    scale = np.asarray(meta["scale"][:6])
    eps = meta["dt"]
    records = {"hmc_prefix": [], "hmc": [], "rw": []}

    def add(label, delta_z, delta_x, log_ratio):
        prob = np.exp(np.minimum(log_ratio, 0.0))
        cosmo = prob[:, None] * np.square(delta_x[:, :6] / scale)
        white = prob * np.sum(np.square(delta_z), axis=-1)
        records[label].append(np.column_stack((prob, white, cosmo)))

    for label in ("hmc", "rw"):
        state = read(folder / "start.npz")
        if label == "rw":
            init = read(folder / "forward.npz")
            state["logp"] = init["parts"].sum(axis=1) + init["ld"]
        for row in meta["moves"]:
            if row["label"] != label:
                continue
            d = read(folder / f"{label}_{row['i']}.npz")
            delta_z = d["proposal"] - state["z"]
            ratio = d["tested"] - state["logp"]
            if label == "hmc":
                # Half-step momenta on either side of the middle kick.
                left = d["p0"] + 0.5 * eps * state["grad"]
                right = d["p1"] - 0.5 * eps * d["proposal_force"]
                np.testing.assert_allclose(delta_z, eps * (left + right), atol=2e-11, rtol=0)
                # Splitting the middle kick in half gives the final momentum of L=1.
                mid = (left + right) * 0.5
                prefix = d["parts_step0"].sum(axis=1) + d["ld_step0"] - state["logp"]
                prefix += 0.5 * np.sum(d["p0"] ** 2 - mid**2, axis=1)
                add("hmc_prefix", eps * left, d["x_step0"] - state["x"], prefix)
                ratio += 0.5 * np.sum(d["p0"] ** 2 - d["p1"] ** 2, axis=1)
                x = d["x_step1"]
            else:
                x = d["trial_x"]
            np.testing.assert_allclose(ratio, d["delta"], atol=2e-11, rtol=0)
            np.testing.assert_allclose(np.exp(np.minimum(0.0, ratio)), d["prob"], atol=2e-11)
            add(label, delta_z, x - state["x"], ratio)
            state = d

    output = dict(
        cosmology=meta["names"][:6],
        scale=scale.tolist(),
        interpretation="Conditional on the saved draws and states. Prefix uses HMC starts only.",
    )
    for label, values in records.items():
        v = np.concatenate(values)
        n_eval = 2 if label == "hmc" else 1
        output[label] = dict(
            trials=len(v),
            mean_acceptance_probability=float(v[:, 0].mean()),
            expected_white_jump_sq=float(v[:, 1].mean()),
            expected_cosmo_jump_sq=float(v[:, 2:].sum(axis=1).mean()),
            expected_cosmo_jump_sq_by_param=v[:, 2:].mean(axis=0).tolist(),
            expected_cosmo_jump_sq_per_new_solve=float(v[:, 2:].sum(axis=1).mean() / n_eval),
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    summary = summarize(args.folder)
    print(json.dumps(summary, indent=2, allow_nan=False))
