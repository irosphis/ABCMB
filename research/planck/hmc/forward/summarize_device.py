"""Audit matched forward paths with the same CLASS, DISCO and Planck controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_combined import errors, load, read, scores, variants


def summarize(folder, controls, data=None):
    names = ("native", "angular", "radial", "both")
    cfg = read(folder)
    if "fused" in cfg["batches"][0]:
        names += ("fused",)
    ref = read(controls/"abcmb")
    if cfg["device"] != ref["device"] or cfg["jax"] != ref["jax"]:
        raise ValueError("Check the device and JAX version before comparing runs")
    x, cubes = load(controls, variants(ref)[0])
    with np.load(folder/"inputs.npz") as inp, np.load(controls/"abcmb/inputs.npz") as old:
        np.testing.assert_array_equal(x, inp["rows"].reshape(x.shape))
        np.testing.assert_allclose(inp["z_reion"], old["z_reion"], rtol=0, atol=1e-9)
        dz = float(np.max(abs(inp["z_reion"]-old["z_reion"])))
    for name in names:
        values = []
        for i in range(5):
            with np.load(folder/f"{name}_{i}.npz") as item:
                values.append(item["c"])
        c = np.concatenate(values)
        assert c.shape == (10, 4, 2509) and np.isfinite(c).all() and not c[:, :, :2].any()
        cubes[name] = c
    pairs = (
        *((a, b) for b in ("tight", "refined") for a in (*names, "disco", "host_fp32")),
        ("native", "host_native"), ("radial", "host"), ("angular", "native"),
        ("both", "radial"), ("both", "angular"), ("both", "host_fp32"),
    )
    if "fused" in names:
        pairs += (("fused", "native"), ("fused", "angular"))
    parts = scores(folder.parent/"device_parts.npz", x, cubes, data, pairs)
    ref_time = read(controls/"disco")
    assert ref_time["device"] == cfg["device"]
    ref_mean = float(np.mean([b["fused_s"] for b in ref_time["batches"][1:]]))
    assert len(cfg["batches"]) == 5
    warm = cfg["batches"][1:]
    return dict(max_delta_z_reion=dz, gpu=cfg, earlier_disco_s=ref_mean,
                mean_background_s=float(np.mean([d["background_s"] for d in warm])),
                mean_evolution_s=float(np.mean([d["pe_s"] for d in warm])),
                mean_projection_s={k: float(np.mean([d[k]["projection_s"] for d in warm]))
                                   for k in names},
                mean_pair_s={k: float(np.mean([d[k]["total_s"] for d in warm])) for k in names},
                errors=[errors(cubes, parts, a, b) for a, b in pairs])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Output of device.py")
    p.add_argument("controls", type=Path, help="Previous chord benchmark with abcmb, disco and class")
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path)
    args = p.parse_args()
    result = summarize(args.folder, args.controls, args.data)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
