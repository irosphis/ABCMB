"""Recompute retained ABCMB states with isolated Cobaya and CLASS, in chain order."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from control import NAMES, check_model, config, get_model, score_supplied
from diagnostics import ess
from samples import blocks, gpu


def compute(folder, source, data, first, stride, limit):
    x, info = gpu(source)
    if info["source"] not in ("ABCMB", "ABCMB-modax"):
        raise ValueError("Use the direct ABCMB chain for this comparison")
    gpu_scores = np.concatenate([a["parts"] for a in blocks(source)])[:len(x)]
    folder.mkdir(exist_ok=True, parents=True)
    settings = config(data)
    brief = dict(names=NAMES, first=first, stride=stride, theory=settings["theory"],
                 components=list(settings["likelihood"]), chains=x.shape[1])
    desc = folder/"config.json"
    if desc.exists() and json.loads(desc.read_text()) != brief:
        raise ValueError("The paired control configuration changed")
    desc.write_text(json.dumps(brief, indent=2, allow_nan=False)+"\n")
    model = get_model(settings)
    check_model(model)
    try:
        for i in range(first-1, min(len(x), limit or len(x)), stride):
            path = folder/f"row_{i+1:06}.npz"
            if path.exists():
                with np.load(path) as f:
                    np.testing.assert_array_equal(x[i], f["x"])
                    np.testing.assert_array_equal(gpu_scores[i], f["abcmb"])
                continue
            parts, spectra, costs = [], [], []
            for position in x[i]:
                t = time.perf_counter()
                post = model.logposterior(dict(zip(NAMES, position, strict=True)))
                cl = model.provider.get_Cl(ell_factor=False, units="FIRASmuK2")
                c = np.stack([cl[k][:2509] for k in ("tt", "ee", "bb", "te")])
                costs.append(time.perf_counter()-t)
                value = np.array([*post.loglikes, sum(post.logpriors)])
                np.testing.assert_allclose(score_supplied(model, position, c), value[:3],
                                           rtol=0., atol=1.e-9)
                if not np.isfinite(value).all() or not np.isfinite(c).all():
                    raise ArithmeticError("Nonfinite endpoint")
                parts.append(value)
                spectra.append(c)
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as stream:
                np.savez(stream, x=x[i], abcmb=gpu_scores[i], cobaya=np.stack(parts),
                         c=np.stack(spectra), elapsed=costs)
            tmp.replace(path)
            print("Round", i+1, "cost", sum(costs), flush=True)
    finally:
        model.close()


def summarize(folder):
    cfg = json.loads((folder/"config.json").read_text())
    x, abc, ref, times = [], [], [], []
    for n, path in enumerate(sorted(folder.glob("row_*.npz"))):
        if int(path.stem.split("_")[1]) != cfg["first"]+n*cfg["stride"]:
            raise ValueError("Noncontiguous audit sample")
        with np.load(path) as f:
            x.append(f["x"])
            abc.append(f["abcmb"])
            ref.append(f["cobaya"])
            times.append(f["elapsed"])
    n = len(x)//4*4
    if n < 12 or cfg["chains"] < 2:
        raise ValueError("Need multiple chains and at least 12 records per chain")
    x = np.stack(x[:n])
    shift = np.stack(ref[:n])-np.stack(abc[:n])
    prior_offset = float(shift[0, 0, 3])
    np.testing.assert_allclose(shift[..., 3], prior_offset, rtol=0., atol=1.e-9)
    if not np.isfinite(shift).all():
        raise ValueError("Nonfinite paired likelihood")
    d = shift[..., :3]
    total = d.sum(axis=-1)
    w = np.exp(total-total.max())
    w /= w.mean()
    report = dict(**cfg, used_per_chain=n, prior_normalization=prior_offset,
                  measured_class_s=float(np.sum(times[:n])),
                  unique_positions=int(len(np.unique(x.reshape(-1, x.shape[-1]), axis=0))),
                  loglike_difference="CLASS minus ABCMB",
                  mean_components=d.mean(axis=(0, 1)).tolist(),
                  sd_components=d.std(axis=(0, 1)).tolist(),
                  mean=float(total.mean()), centered_rms=float(total.std()),
                  range=[float(total.min()), float(total.max())],
                  simall_changes=int(np.sum(abs(d[..., 2])>1.e-9)),
                  kish_fraction=float(1./(w*w).mean()), largest_share=float(w.max()/w.size),
                  parameters={})
    for i, name in enumerate(cfg["names"]):
        v = x[:, :, i]
        mu, b = v.mean(), (v*w).mean()
        sd = v.std(ddof=1)
        influence = w*(v-b)-(v-mu)
        if not np.isfinite(sd) or sd <= 0.:
            raise ValueError(f"No posterior variation for {name}")
        effective = (ess(influence.T.reshape(2*cfg["chains"], -1))
                     if np.ptp(influence) else float(influence.size))
        error = influence.std(ddof=1)/np.sqrt(effective)
        linear = ((v-mu)[..., None]*d).mean(axis=(0, 1))
        report["parameters"][name] = dict(
            sample_mean=mu, weighted_mean=b, sd=sd, difference=b-mu,
            shift_in_sd=(b-mu)/sd, difference_mcse=error, mcse_in_sd=error/sd,
            influence_ess=effective, linear_components_in_sd=(linear/sd).tolist())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--first", type=int, default=528, help="First retained one-based round")
    p.add_argument("--stride", type=int, default=16)
    p.add_argument("--limit", type=int, help="Last one-based round to evaluate")
    args = p.parse_args()
    if args.gpu:
        if not args.data or min(args.first, args.stride) < 1:
            p.error("Provide the data directory and a positive first round and stride")
        compute(args.out, args.gpu, args.data, args.first, args.stride, args.limit)
    report = summarize(args.out)
    (args.out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["used_per_chain"], report["centered_rms"], report["kish_fraction"])
