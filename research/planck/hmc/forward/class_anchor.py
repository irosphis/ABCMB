"""Build an independent linear CLASS reference for the ten frozen forward inputs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

REVISION = "e85808324f51fc694d12e3ed7439552a3c3f9540"
TNU = 0.71611
SETTINGS = dict(
    output="tCl,pCl,lCl", lensing="yes", accurate_lensing=1, l_max_scalars=2508,
    delta_l_max=1254, T_cmb=2.7255, YHe=0.2454006, Omega_k=0, k_pivot=0.05,
    N_ncdm=1, m_ncdm=0.06, T_ncdm=TNU, N_ur=3.046 - (TNU / (4/11)**(1/3))**4,
    recombination="HyRec", reio_parametrization="reio_camb", reionization_width=0.5,
    reionization_exponent=1.5, helium_fullreio_redshift=3.5, helium_fullreio_width=0.5,
    format="class", overwrite_root="yes", radiation_streaming_approximation=2,
)
REFINEMENT = dict(
    l_max_g=20, l_max_pol_g=16, l_max_ur=25, l_max_ncdm=25,
    tol_perturbations_integration=3e-6, perturbations_sampling_stepsize=0.05,
    k_max_tau0_over_l_max=2.3, k_step_sub=0.03, k_step_super=0.001,
    l_logstep=1.05, l_linstep=27, q_linstep=0.30,
)

TIGHT = dict(
    l_max_g=30, l_max_pol_g=20, l_max_ur=33, l_max_ncdm=33,
    tol_perturbations_integration=1.5e-6, perturbations_sampling_stepsize=0.03,
    k_max_tau0_over_l_max=2.6, k_step_sub=0.022, k_step_super=0.0006,
    l_logstep=1.035, l_linstep=25, q_linstep=0.22,
)

# Numerical overrides shared by fixed-position replays and independent chains.
RESOLUTIONS = {"base": {}, "refined": REFINEMENT, "tight": TIGHT}


def solve(executable, folder, params, row, threads):
    wb, wc, h, z, amplitude, tilt = row
    root = folder / "reference"
    config = dict(params, root=root, omega_b=wb, omega_cdm=wc, h=h, z_reio=z,
                  A_s=1.e-10 * np.exp(amplitude), n_s=tilt)
    ini = folder / "anchor.ini"
    ini.write_text("".join(f"{k} = {v}\n" for k, v in config.items()))
    spectrum = folder / "reference_cl_lensed.dat"
    spectrum.unlink(missing_ok=True)
    start = time.perf_counter()
    subprocess.run([str(executable), str(ini)], check=True,
                   env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
    elapsed = time.perf_counter() - start
    header = [s for s in spectrum.read_text().splitlines() if s.startswith("#")]
    assert "dimensionless" in header[0] and "l(l+1)/2pi" in header[0]
    assert header[-1].split()[1:6] == ["1:l", "2:TT", "3:EE", "4:TE", "5:BB"]
    data = np.loadtxt(spectrum)
    ell = np.arange(2, 2509)
    np.testing.assert_array_equal(data[:, 0], ell)
    cl = np.zeros((4, 2509))
    cl[:, 2:] = data[:, [1, 2, 4, 3]].T * (2.7255e6)**2 * 2*np.pi / (ell * (ell+1))
    assert np.isfinite(cl).all()
    return cl, elapsed


def run(args):
    executable = args.executable.resolve()
    rev = subprocess.check_output(["git", "-C", str(executable.parent), "rev-parse", "HEAD"],
                                  text=True).strip()
    if rev != REVISION:
        raise ValueError(f"Expected CLASS {REVISION}, found {rev}")
    subprocess.run(["git", "-C", str(executable.parent), "diff", "--exit-code", "HEAD"], check=True)
    with np.load(args.inputs) as f:
        x = f["rows"][:, :, :6].copy()
        x[:, :, 3] = f["z_reion"]
    assert x.shape == (5, 2, 6)
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(commit=rev, threads=args.threads, runs={})
    # The extra case varies the neutrino convention alone on the default grid.
    # It uses the temperature from DISCO's mass-to-temperature conversion.
    cases = dict(base={}, refined=REFINEMENT,
                 neutrino=dict(N_ur=2.046, T_ncdm=1/(1.62581581e4 * 8.617333262e-5)))
    cases["tight"] = TIGHT
    if args.tight_only:
        report = json.loads((args.out / "summary.json").read_text())
        assert report["commit"] == rev and report["threads"] == args.threads
        for i in range(5):
            with np.load(args.out / f"refined_{i}.npz") as saved:
                np.testing.assert_array_equal(x[i], saved["input"])
        cases = {"tight": TIGHT}
    with tempfile.TemporaryDirectory() as tmp:
        for label, overrides in cases.items():
            config = SETTINGS | overrides
            elapsed = []
            report["runs"][label] = dict(parameters=config, seconds=elapsed)
            for i, batch in enumerate(x):
                pair = []
                for row in batch:
                    cl, seconds = solve(executable, Path(tmp), config, row, args.threads)
                    pair.append(cl)
                    elapsed.append(seconds)
                np.savez(args.out / f"{label}_{i}.npz", c=np.stack(pair), input=batch)
                print(label, i, elapsed[-2:], flush=True)
                (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--tight-only", action="store_true")
    run(parser.parse_args())
