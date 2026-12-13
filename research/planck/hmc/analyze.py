"""Rebuild synchronized gradient costs, motion and direct finite differences. No ESS on pilot chains."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def read(f):
    return json.loads(f.read_text())


def summarize(out):
    m = read(out / "summary.json")
    seed = np.load(out / "seed.npz")
    f = np.load(out / "forward.npz")
    assert seed["c"].shape == (2, 4, 2509) and seed["jac"].shape == (6, 2, 4, 2509)
    np.testing.assert_array_equal(f["x"], seed["x"])
    err = seed["c"] - f["c"]
    assert np.isfinite(err).all()
    result = dict(
        names=m["names"],
        device=m["device"],
        solver=["TT", "EE", "BB", "TE"],
        peak_normalized=np.max(abs(err), axis=-1) / np.max(abs(f["c"]), axis=-1),
        delta_planck=np.sum(seed["parts"][:, :3] - f["parts"][:, :3], axis=1),
        peak_bytes=max((a["peak_bytes"] or 0) for a in m["events"]),
        timings={},
        samples={},
        fd={},
    )
    for key in ("init_g", "g", "init_f", "f", "fd"):
        stages = ["bg", "pe", "cls", "score"] + (["pullback"] if key.endswith("g") else [])
        events = [[a for a in m["events"] if a["phase"] == key + "_" + s] for s in stages]
        n = min(len(v) for v in events)
        if not n:
            continue
        time = np.array([[row["seconds"] for row in v[:n]] for v in events])
        xla = np.array([[row["xla_s"] for row in v[:n]] for v in events])
        result["timings"][key] = dict(
            count=n,
            mean_s=time.sum(axis=0).mean(),
            totals_s=time.sum(axis=0),
            stages_s=dict(zip(stages, time.mean(axis=1))),
            xla_s=xla.sum(),
            theory_s=time[:3].sum(axis=0).mean(),
            median_s=np.median(time.sum(axis=0)),
        )
    for i, name in enumerate(m["names"][:6]):
        path = out / f"fd_{i}.npz"
        if not path.exists():
            continue
        d = np.load(path)
        h = float(d["step"])
        np.testing.assert_allclose(d["x"].mean(axis=0), seed["x"][0], atol=2e-12, rtol=0)
        np.testing.assert_allclose(d["x"][0] - d["x"][1], 2 * h * np.eye(27)[i], atol=2e-12, rtol=0)
        fd = (d["c"][0] - d["c"][1]) / (2 * h)
        ad = seed["jac"][i, 0]
        comps = (d["parts"][0] - d["parts"][1]) / (2 * h)
        raw = comps[0] + comps[1] + comps[3]
        scale = m["scale"][i]
        result["fd"][name] = dict(
            step=h,
            relative_l2=np.linalg.norm(fd - ad, axis=-1) / np.linalg.norm(fd, axis=-1),
            score_ad_scaled=seed["force"][0, i] * scale,
            score_fd_scaled=raw * scale,
            ad_minus_fd_scaled=(seed["force"][0, i] - raw) * scale,
            lowE_jump=float(d["parts"][0, 2] - d["parts"][1, 2]),
        )
    for label in ["rw", "hmc"]:
        moves = [r for r in m["moves"] if r["label"] == label]
        if not moves:
            continue
        data = [dict(np.load(out / f"{label}_{i}.npz")) for i in range(len(moves))]
        accepted = np.stack([s["accept"] for s in data])
        xyz = np.stack([seed["x"]] + [s["x"] for s in data])
        np.testing.assert_array_equal(xyz[1:][~accepted], xyz[:-1][~accepted])
        z = np.stack([np.load(out / "start.npz")["z"]] + [s["z"] for s in data])
        d = np.diff(z, axis=0)
        c = np.diff(xyz[:, :, :6], axis=0) / np.array(m["scale"][:6])
        dt = np.array([r["seconds"] for r in moves])
        prob = np.stack([s["prob"] for s in data])
        np.testing.assert_allclose(prob, np.asarray([r["prob"] for r in moves]))

        def motion(v):
            return np.square(v).sum(axis=-1).mean(), np.square(v).sum() / dt.sum()

        result["samples"][label] = dict(
            rounds=len(moves),
            accepted=int(accepted.sum()),
            accept_by_chain=accepted.sum(0),
            trials=accepted.size,
            mean_probability=prob.mean(),
            seconds_per_round=dt.mean(),
            divergent=sum(int(np.sum(s["delta"] < -1000)) for s in data),
            seconds=dt.sum(),
            max_abs_delta=max(float(abs(s["delta"]).max()) for s in data),
            round_s=dt,
            white_esjd=motion(d)[0],
            white_squared_motion_per_s=motion(d)[1],
            scaled_cosmo_esjd=motion(c)[0],
            scaled_cosmo_squared_motion_per_s=motion(c)[1],
        )
        with (out.parent / f"{label}.csv").open("w") as fp:
            w = csv.writer(fp)
            w.writerow(["round", "chain", "accept", "prob", "logp_transformed", *m["names"]])
            for t, item in enumerate(data):
                for j in range(2):
                    w.writerow(
                        [t + 1, j, int(accepted[t, j]), prob[t, j], item["logp"][j], *xyz[t + 1, j]]
                    )
    timing = result["timings"]
    if "g" in timing and "f" in timing:
        result["R"] = timing["g"]["mean_s"] / timing["f"]["mean_s"]
        result["R_theory"] = timing["g"]["theory_s"] / timing["f"]["theory_s"]
    if (out / "gpu_samples.csv").exists():
        with (out / "gpu_samples.csv").open() as f:
            reader = csv.reader(f)
            next(reader)
            samples = np.array(
                [
                    [
                        datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f")
                        .replace(tzinfo=timezone.utc)
                        .timestamp(),
                        float(mem.split()[0]),
                        float(util.split()[0]),
                    ]
                    for t, mem, util in reader
                ]
            )
        result["smi_peak_mib"] = samples[:, 1].max()
        for label, stats in result["samples"].items():
            mask = np.zeros(len(samples), bool)
            for row in m["moves"]:
                if row["label"] == label:
                    mask |= (samples[:, 0] <= row["wall"]) & (
                        samples[:, 0] > row["wall"] - row["seconds"]
                    )
            if np.any(mask):
                stats.update(
                    telemetry_samples=int(mask.sum()),
                    peak_mib=samples[mask, 1].max(),
                    mean_util=samples[mask, 2].mean(),
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("forces"))
    a = parser.parse_args()
    r = summarize(a.folder)
    text = json.dumps(r, default=lambda x: np.asarray(x).tolist(), allow_nan=False, indent=2)
    (a.folder.parent / "analysis.json").write_text(text + "\n")
    print("R", r.get("R"), "device peak MiB", r.get("smi_peak_mib"))
    for k, t in r["timings"].items():
        print(k, t["count"], t["mean_s"], t["xla_s"])
    for k, v in r["samples"].items():
        print(k, v["accepted"], v["trials"], v["seconds_per_round"])
    for k, v in r["fd"].items():
        print(k, v["relative_l2"], v["score_ad_scaled"], v["score_fd_scaled"])


if __name__ == "__main__":
    main()
