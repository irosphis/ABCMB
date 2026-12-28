# Forward-mode ABCMB and force-corrected Planck HMC

[ABCMB with modax and Enzyme](modax_pe/README.md) · [Direct gradients inside BlackJAX](modax_pe/DIRECT.md) · [Four-chain Planck posterior](reference/MIXED.md) · [Independent CLASS checks](reference/README.md)

[ABCMB and DISCO performance study](PERFORMANCE.md) · [Single-factor T4 result](forward/CHORD.md) · [Four-source tests](operator/FEEDBACK.md) · [Fused CUDA trajectory](operator/TRAJECTORY.md)

[Method and equations](METHOD.md) · [Measured results](RESULTS.md) · [Implicit stage sensitivities](IMPLICIT.md) · [L4 comparison](implicit/RESULTS.md) · [Indexed saves and T4 measurements](history/README.md) · [Sparse and dense grids on a T4](grid/README.md) · [Cyclic reduction and grid accuracy](stage/README.md) · [Selective saves and step counts](moments/README.md) · [Linear precision](precision/README.md) · [Matched DISCO forward reference](forward/README.md) · [Shared stage factorizations](shared/README.md) · [Reusable projection](projection/README.md) · [Active perturbation equations](operator/README.md)

This directory tests externally supplied forces in a fixed-length BlackJAX
integrator. The original SimAll log likelihood enters both endpoints. It
never supplies a force. The main experiment updates 27 parameters jointly.
The four-chain conditional experiment keeps the cosmology and lensed spectra
fixed and updates only 21 nuisance parameters. Both are research benchmarks.

## Environment

Follow the [parent setup](../README.md) including the ESA archive checksum,
the pinned clipy commit and the Python 3.12 environment. Run from
`research/planck` with the package installed. Use fresh output directories.
Pre-existing paths named in these commands should be preserved elsewhere.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset CLIPY_NOJAX
```

## Full CUDA experiment

```bash
export JAX_PLATFORMS=cuda,cpu
python hmc/run_forces.py --data data --out forces
python hmc/analyze.py forces
python hmc/jumps.py forces > prefix-check.json
```

The defaults use two starting points and the original Planck 2018 Plik
TTTEEE, Commander TT and SimAll EE likelihoods. Lensing reconstruction is
off. The six-direction gradient includes the effect of lensing the CMB.
A single experiment shares the compiled stages across the pilot, leapfrog
substeps and finite-difference checks. The pilot uses a fixed-length two-step
trajectory and cached forces at the old position. The symmetric random walk
uses the same frozen coordinate transform. The two samplers use independent
seeds. Each new position costs a direct solve. No neural network is involved.

The initial Jacobian sets the metric once. Only four directions enter the
background and perturbation equations. The check below compares that choice
to all six on a coarse, lensed grid. If changing model equations, verify
again which parameters enter only the primordial spectrum.

`summary.json` stores synchronized stage times, XLA duration events,
allocator high-water marks and proposal diagnostics. Initial evaluations are
separate. `seed.npz` includes the two initial spectra and their six tangents.
The step files contain proposals, momenta, gradients, component log densities,
random keys, and spectra before the accept/reject decision. A rejected move
retains the old position, density and force. The run stops on non-finite
saved values. It is a timing and replay experiment, too short for posterior
constraints. `analyze.py` also reads optional one-second
`nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv`
records in forces/gpu_samples.csv with UTC timestamps.

`jumps.py` uses the saved momenta and densities to estimate the squared
jump averaged over the acceptance uniform at each observed proposal. For
two-step HMC it also reconstructs the first step in isolation. The prefix
uses the two-step chain starts and does not describe a separate Markov chain.

## Verification on CPU

```bash
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/check_hmc.py
python hmc/check_directions.py --coarse
python hmc/check_score.py --data data forces/seed.npz score-check.json
python hmc/replay.py --data data --out forces
python hmc/project_fd.py --data data forces
```

The score test perturbs the spectra along the saved tangents and checks
nuisance derivatives without calling the ODE. The separate `fd_*.npz` files
contain fresh plus and minus cosmologies. The replay rebuilds the parameter
transform, the Planck score, gradient contraction, leapfrog path, independent
log-uniform decisions and the effect of omitting the lowE correction. It
does not independently validate the ODE or replace clipy with clik.

## Conditional comparison

```bash
python hmc/conditional.py --data data --anchor forces/seed.npz
python hmc/diagnostics.py conditional
python hmc/conditional.py --data data --anchor forces/seed.npz --out isolated --only-rw
python hmc/comparison.py
```

Any anchor file must contain the two arrays x and c in the same parameter and
spectrum convention. The experiment uses their first row only. The reported
conditional runs used the archived `score_init.npz` from the earlier L4 forward
run. To reproduce that anchor from the [Schur measurement](../schur/README.md),
use the first block of the previous sampler and pass `score_init.npz` to both
conditional commands.

```python
import numpy as np
with np.load("out/schur_0.npz") as block:
    np.savez("score_init.npz", x=block["x"][0], c=block["spectra"][0])
```

The separate random-walk timing excludes contention from another compilation
on the same CPU. The comparison checks that repeating the run reproduced
the parameter paths and acceptance flags. ESS/s uses the last 24 blocks for
both methods. The four-chain conditional timings do not include a Boltzmann
solve. The optional private verification archive contains trial arrays,
hardware telemetry and the precise scripts used on Colab.
