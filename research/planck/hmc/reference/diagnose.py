"""Joint cosmological and nuisance diagnostics, retaining rejected positions."""

import argparse
import json
from pathlib import Path

import numpy as np

from diagnostics import ess, stats
from samples import NAMES, cpu, gpu


def summarize(raw, info, burn=.25):
    discard = int(len(raw)*burn)
    n = (len(raw)-discard)//4*4
    if n < 16 or raw.shape[1] < 2:
        raise ValueError("At least 16 retained samples per chain and two chains required")
    x = raw[discard:discard+n]
    if not np.isfinite(x).all() or np.any(np.var(x, axis=(0, 1)) <= 0.):
        raise ArithmeticError("Check for nonfinite results or constant coordinates")
    names = NAMES
    mean = np.mean(x, axis=(0, 1))
    std = np.std(x, axis=(0, 1), ddof=1)
    percentiles = [.025, .16, .5, .84, .975]
    q = np.quantile(x, percentiles, axis=(0, 1))
    variables = {}
    for i, name in enumerate(names):
        values = x[..., i]
        chains = values.T.reshape(x.shape[1]*2, -1)
        rhat, bulk, tail = stats(values)
        mean_ess = ess(chains)
        centered = values-values.mean(axis=0)
        r1 = np.sum(centered[1:]*centered[:-1])/np.sum(centered**2)
        variables[name] = dict(mean=mean[i], sd=std[i], quantiles=q[:, i].tolist(),
                               rhat=rhat, ess_bulk=bulk, ess_tail=tail, ess_mean=mean_ess,
                               mcse=std[i]/np.sqrt(mean_ess), lag1=r1,
                               by_chain=values.mean(axis=0).tolist())
        if "session_wall_s" in info:
            variables[name]["bulk_per_wall_s"] = bulk/info["session_wall_s"]
    c = np.corrcoef(x.reshape(-1, len(names)).T)
    z = (x[..., :6]-mean[:6])/std[:6]
    # Delta method for the sampling error of each correlation coefficient.
    ce = np.zeros((6, 6))
    for i in range(6):
        for j in range(i):
            u, v = z[..., i], z[..., j]
            influence = u*v-.5*c[i, j]*(u*u+v*v)
            error = np.std(influence, ddof=1)/np.sqrt(ess(influence.T.reshape(2*x.shape[1], -1)))
            ce[i, j] = ce[j, i] = error
    def limits(labels):
        groups = [variables[k] for k in labels]
        return dict(max_rhat=max(a["rhat"] for a in groups),
                    min_ess_bulk=min(a["ess_bulk"] for a in groups),
                    min_ess_tail=min(a["ess_tail"] for a in groups))
    result = dict(run=info, names=names, burn_fraction=burn, discarded_per_chain=discard,
                  kept_per_chain=n, quantile_levels=percentiles, parameters=variables,
                  cosmology=limits(names[:6]), joint=limits(names), correlation=c.tolist(),
                  cosmology_correlation_mcse=ce.tolist())
    return result, x


def comparison(a, b):
    """Each calculation is a separate run, with independently generated momenta."""
    if a["names"] != b["names"]:
        raise ValueError("Unexpected parameter order")
    result = {}
    for k in a["names"]:
        x, y = a["parameters"][k], b["parameters"][k]
        delta = x["mean"]-y["mean"]
        se = np.hypot(x["mcse"], y["mcse"])
        result[k] = dict(difference=delta, pooled_mcse=se, mcse_units=delta/se,
                         posterior_sd_units=delta/np.sqrt((x["sd"]**2+y["sd"]**2)*.5),
                         sd_ratio=x["sd"]/y["sd"])
    corr = (np.asarray(a["correlation"])-np.asarray(b["correlation"]))[:6, :6]
    se = np.hypot(a["cosmology_correlation_mcse"], b["cosmology_correlation_mcse"])
    return dict(first=a["run"]["source"], second=b["run"]["source"], parameters=result,
                correlations=corr.tolist(), pooled_correlation_mcse=se.tolist(),
                correlation_mcse_units=np.divide(corr, se, out=np.zeros_like(corr),
                                                 where=se > 0.).tolist())


def write(data, path):
    path.write_text(json.dumps(data, allow_nan=False, indent=2)+"\n")


def run(out, gpu_folder=None, cpu_folder=None, burn=.25):
    out.mkdir(exist_ok=True, parents=True)
    report = {}
    for label, path, reader in (("gpu", gpu_folder, gpu), ("cpu", cpu_folder, cpu)):
        if not path:
            continue
        raw, info = reader(path)
        report[label], x = summarize(raw, info, burn)
        write(report[label], out/(label+".json"))
        np.savez(out/(label+".npz"), x=x, names=NAMES)
        print(label, report[label]["cosmology"], "all parameters", report[label]["joint"])
    if "gpu" in report and "cpu" in report:
        write(comparison(report["gpu"], report["cpu"]), out/"comparison.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", type=Path)
    p.add_argument("--cpu", type=Path)
    p.add_argument("--burn", type=float, default=.25)
    a = p.parse_args()
    if not (a.gpu or a.cpu) or not 0. <= a.burn < 1.:
        p.error("Expected at least one chain folder and a burn fraction in [0, 1)")
    run(a.out, a.gpu, a.cpu, a.burn)
