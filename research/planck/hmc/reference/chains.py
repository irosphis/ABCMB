"""One independently seeded Cobaya chain with separate slow and fast blocks."""

import argparse
import json
from pathlib import Path
import time

from control import config, COSMO, FIXTURE, NAMES, np

from cobaya.run import run


def covariance(metric):
    """Convert the pilot spectral metric to proposal widths in physical coordinates.

    This controls proposals only. The CPU reference evaluates all components
    with CLASS and Cobaya on every slow proposal, using the original priors.
    """
    with np.load(metric) as f:
        root = f["root"]
        eigen = f["eigs"]
    # The pilot used a 0.35 diagonal floor in standardized coordinates.
    inv = np.linalg.inv(root)
    precision = inv.T @ inv - .35*np.eye(len(NAMES))
    np.testing.assert_allclose(np.linalg.eigvalsh(precision), np.maximum(eigen, 0.),
                               rtol=1.e-10, atol=1.e-10)
    scale = np.asarray(FIXTURE["scale"])
    proposal = precision+.005*np.eye(len(NAMES))
    # Bound the optical-depth proposal in the absence of lowE curvature.
    # SimAll remains the only low-ell EE likelihood in the target.
    proposal[3, 3] += (scale[3]/.008)**2
    return scale[:, None]*np.linalg.inv(proposal)*scale[None, :]


def sample(data, folder, chain, metric, count, resume):
    folder.mkdir(parents=True, exist_ok=True)
    prefix = folder/f"chain_{chain}"
    if not resume and list(folder.glob(prefix.name+".*")):
        raise FileExistsError(prefix)
    seed = 718204+chain
    params = np.asarray(FIXTURE["center"], dtype=np.float64)
    cov = covariance(metric)
    config_path = folder/"proposal.txt"
    if config_path.exists():
        np.testing.assert_allclose(cov, np.loadtxt(config_path), rtol=1.e-11, atol=1.e-13)
    else:
        temp = folder/f"initial_{chain}.txt"
        np.savetxt(temp, cov, header=" ".join(NAMES))
        temp.replace(config_path)
    info = config(data)
    rng = np.random.default_rng(seed)
    noise = rng.multivariate_normal(np.zeros(len(params)), cov)
    for i, name in enumerate(COSMO):
        setting = info["params"][name]
        location = float(params[i]+.6*noise[i])
        if not setting["prior"]["min"] < location < setting["prior"]["max"]:
            raise ValueError("Invalid initial position")
        setting["ref"] = location
    info.update(
        output=str(prefix), resume=resume, timing=True,
        sampler={"mcmc": dict(
            seed=seed, max_samples=count, burn_in=0, max_tries=2000,
            covmat=str(config_path.resolve()), learn_proposal=False,
            learn_every=400, Rminus1_stop=0., proposal_scale=2.4,
            blocking=[[1, list(COSMO)], [2, NAMES[6:]]], oversample_thin=False,
            measure_speeds=False, output_every=50)},
    )
    start = time.time()
    _, runner = run(info)
    elapsed = time.time()-start
    report = dict(chain=chain, seconds=elapsed, samples=runner.n(), seed=seed,
                  resumed=resume, acceptance=float(runner.get_acceptance_rate()))
    (folder/f"runtime_{chain}.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chain", type=int, required=True)
    parser.add_argument("--metric", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    sample(args.data, args.out, args.chain, args.metric, args.count, args.resume)
