"""Time the paired benchmark and compare all methods to a common CLASS calculation.

Use --data to evaluate Planck once. With no --data, replay the saved likelihood
values, including the extra midpoint calls used to measure the Plik distance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANCHORS = ("tight", "refined", "base", "neutrino")


def variants(cfg):
    if isinstance(cfg["linear_precision"], dict):
        assert cfg["linear_precision"] == dict(cyclic="fp64", host="fp64", host_fp32="fp32")
        a, b = "host", "host_fp32"
    else:
        a, b = "shared", "colored"
    native_a, native_b = f"{a}_native", f"{b}_native"
    models = ("cyclic", a, b, native_a, native_b)
    comparisons = (
        *((name, "tight") for name in (*models, "disco", "refined", "base")),
        *((name, "refined") for name in (*models, "disco", "base")),
        ("neutrino", "base"), (b, a), (native_b, native_a),
        (native_a, "cyclic"), (a, native_a), (b, native_b),
        ("disco", "cyclic"), ("disco", b),
    )
    if a == "host":
        comparisons += ((a, "cyclic"), (b, "cyclic"), (native_b, "cyclic"))
    return models, comparisons


def read(folder):
    return json.loads((folder / "summary.json").read_text())


def load(root, models):
    points = json.loads((HERE.parent / "stage/points.json").read_text())
    x = np.array([points["seed_x"]] + [v for m in points["moves"] for v in m["positions"]])
    assert x.shape == (5, 2, 27)
    with np.load(root / "abcmb/inputs.npz") as data:
        np.testing.assert_array_equal(x, data["rows"])
        rows = x[:, :, :6].copy()
        rows[:, :, 3] = data["z_reion"]
    cubes = {}
    for key in (*models, "disco", *ANCHORS):
        folder = "abcmb" if key in models else "class" if key in ANCHORS else "disco"
        prefix = "pair" if key == "disco" else key
        batches = []
        for i in range(5):
            with np.load(root / folder / f"{prefix}_{i}.npz") as f:
                if folder != "abcmb":
                    np.testing.assert_array_equal(rows[i], f["input"])
                if key == "disco":
                    np.testing.assert_allclose(f["c"], f["split"], atol=1e-8, rtol=1e-10)
                batches.append(f["c"])
        a = np.concatenate(batches)
        assert a.shape == (10, 4, 2509) and np.isfinite(a).all() and not a[:, :, :2].any()
        cubes[key] = a
    return x.reshape(10, 27), cubes


def scores(path, x, cubes, data, comparisons):
    fingerprint = np.frombuffer(hashlib.sha256(b"".join(
        a.tobytes() for a in (x, *cubes.values()))).digest(), dtype=np.uint8)
    if data is not None:
        import jax
        from target import build_target

        assert jax.default_backend() == "cpu" and jax.config.x64_enabled
        spec = json.loads((HERE.parents[1] / "nuisance.json").read_text())
        score = build_target(data, spec)[3]
        parts = {k: np.asarray(score(x, a)) for k, a in cubes.items()}
        for a, b in comparisons:
            parts[f"mid_{a}_{b}"] = np.asarray(score(x, (cubes[a] + cubes[b]) / 2))[:, 0]
        assert all(np.isfinite(a).all() for a in parts.values())
        np.savez(path, fingerprint=fingerprint, **parts)
    with np.load(path) as f:
        np.testing.assert_array_equal(f["fingerprint"], fingerprint)
        return {k: f[k] for k in f.files if k != "fingerprint"}


def errors(cubes, parts, a, b):
    delta = parts[a] - parts[b]
    assert delta.shape == (10, 4) and not delta[:, 3].any()
    ll = delta[:, :3].sum(axis=1)
    # Plik is quadratic for fixed nuisance parameters. The distance in
    # binned data space is independent of the residual against the sky.
    squared = 8 * parts[f"mid_{a}_{b}"] - 4 * (parts[a][:, 0] + parts[b][:, 0])
    assert squared.min() > -2e-8
    distance = np.sqrt(np.maximum(0, squared))
    dc = abs(cubes[a][:, :, 2:] - cubes[b][:, :, 2:])
    norm = abs(cubes[b][:, :, 2:]).copy()
    norm[:, 3] = np.sqrt(norm[:, 0] * norm[:, 1])
    assert np.all(norm > 0)
    ell = np.arange(2, 2509)
    return dict(first=a, second=b, planck_delta=ll.tolist(),
                max_abs_parts=abs(delta[:, :3]).max(axis=0).tolist(),
                changed_lowE=int(np.count_nonzero(delta[:, 2])),
                max_abs_planck=float(abs(ll).max()), centered_rms=float(np.std(ll)),
                plik_distance=distance.tolist(), rms_plik_distance=float(np.sqrt(np.mean(distance**2))),
                max_normalized=(dc / norm).max(axis=(0, 2)).tolist(),
                max_abs_TE_Cl_uK2=float(dc[:, 3].max()),
                max_abs_TE_Dl_uK2=float((dc[:, 3] * ell * (ell + 1) / (2*np.pi)).max()))


def summary(root, data):
    cfg, ref = read(root / "abcmb"), read(root / "disco")
    assert cfg["device"] == ref["device"]
    assert cfg["jax"] == "0.8.1" and ref["jax"] == "0.10.2"
    models, comparisons = variants(cfg)
    x, cubes = load(root, models)
    parts = scores(root / "parts.npz", x, cubes, data, comparisons)
    stats = [errors(cubes, parts, a, b) for a, b in comparisons]
    assert len(cfg["batches"]) == len(ref["batches"]) == 5
    mean = lambda values: float(np.mean(values))
    fused = mean([d["fused_s"] for d in ref["batches"][1:]])
    ode = mean([d["ode_s"] for d in ref["batches"][1:]])
    proj = mean([d["projection_s"] for d in ref["batches"][1:]])
    results = dict(disco=dict(fused_s=fused, ode_s=ode, projection_s=proj, points_per_s=2/fused))
    for k in models:
        label, native = k.removesuffix("_native"), k.endswith("_native")
        rows = [b[label] for b in cfg["batches"][1:]]
        key = "native_" if native else ""
        bg = mean([r["background_s"] for r in rows])
        pe = mean([r["pe_s"] for r in rows])
        los = mean([r[key + "projection_s"] for r in rows])
        times = [r[key + "total_s"] for r in rows]
        total = mean(times)
        np.testing.assert_allclose(total, bg+pe+los, atol=1e-10, rtol=0)
        results[k] = dict(background_s=bg, pe_s=pe, projection_s=los, total_s=total,
                          warm_s=times, points_per_s=2/total, over_disco=total/fused,
                          speedup=results.get("cyclic", {}).get("total_s", total)/total,
                          fraction_before_projection=(bg+pe-ode)/(total-ode-proj))
    return dict(timings=results, errors=stats, abcmb=cfg, disco=ref, anchor=read(root / "class"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    opts.output.write_text(json.dumps(summary(opts.root, opts.data), indent=2, allow_nan=False) + "\n")
