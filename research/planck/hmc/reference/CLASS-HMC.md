# Independent CLASS trajectories with the frozen BlackJAX proposal

[Means and differences](class-comparison.json) · [ABCMB baseline](MIXED.md) ·
[Metropolis control](METROPOLIS.md) · [Matched scores](REPLAY.md)

The six physical means of the independent CLASS and cooperative CUDA
chains agree to within 0.71 pooled Monte Carlo standard errors.
The largest shift is 0.0161 posterior standard deviations. The maximum
absolute change in a cosmological correlation coefficient is 0.02255,
and the largest standardized correlation change is 1.25 or less.
Among all 27 means the maximum standardized difference is 2.0004 or less.

Both runs have the [same Planck inputs and priors](README.md), including
uniform h. Each endpoint uses lensed spectra, Plik TTTEEE, Commander TT
and original discrete SimAll EE. Reconstruction is off. The independent
CLASS 3.4.4.0 calculation uses HyRec and the NumPy clipy interface via
Cobaya 3.6.2. The GPU run uses ABCMB, HyRex, the moving mixed projector
and JAX clipy. This tests the two theory calculations and interfaces.
The two likelihood implementations share clipy.

## Results

Entries report means and marginal standard deviations. The last column
uses the independent standard errors of the two means added in quadrature.
Post-warmup samples include rejections.

| Parameter | CUDA | CLASS | CLASS minus CUDA in MCSE |
|---|---:|---:|---:|
| omega_b | 0.02234734 ± 0.0001517 | 0.02234489 ± 0.0001522 | -0.707 |
| omega_c | 0.1200953 ± 0.001373 | 0.1201068 ± 0.001377 | +0.343 |
| h | 0.6730942 ± 0.006106 | 0.6730097 ± 0.006122 | -0.567 |
| tau | 0.05452138 ± 0.00801 | 0.05440327 ± 0.007786 | -0.617 |
| ln1e10As | 3.04423 ± 0.01636 | 3.04437 ± 0.01597 | +0.364 |
| ns | 0.9640127 ± 0.004425 | 0.9640816 ± 0.004493 | +0.621 |

| Run | Retained | Max R-hat | Min bulk ESS | Min tail ESS |
|---|---:|---:|---:|---:|
| CUDA | 12,288 | 1.00191 | 4,209 | 5,876 |
| CLASS | 6,144 | 1.00261 | 1,746 | 2,284 |

The diagnostics above include all 27 coordinates. The CLASS run accepted
6,921 of 8,192 trajectory proposals and 7,205 of 8,192 foreground proposals.
The CPU replay reproduced all decisions. Dropping SimAll from the main
acceptance ratio would change 1,817 decisions on these proposals. The
172 archived spectra agree with replayed component scores to 6.6e-12.

The independent tilt difference is +0.000069 ± 0.000111. The
384-position reweighting estimate is +0.000300 ± 0.000068. The
difference between the estimates is 1.78 pooled standard errors.
The small difference between chain means cannot exclude a systematic
tilt offset. Resolving that offset motivates the separate
[resolution calculation](RESOLUTION.md).

## Reproduction

Use the two [Python environments](README.md) and the fixed expansion
of the CUDA baseline. The [archived driver revision](https://github.com/irosphis/ABCMB/tree/290b28d9c8a9fc69ccaa952db22fdeec5d8828c0/research/planck/hmc)
contains the sampler and the worker. Each proposal has five leapfrog
steps under a frozen second-order spectral expansion, followed by
one actual theory calculation and the original likelihood. CLASS
runs in four independent CPU workers. The starting pilot is shared,
the seed is independent, and the conditional nuisance update reuses
the retained spectrum. The first 512 of 2,048 rounds are discarded
in each CLASS chain.

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset CLIPY_NOJAX
python "$HMC/run_tangent.py" --reference-python "$CLASS_PY" --reference-workers 4 \
    --anchor-from "$ANCHOR" --chains 4 --seed 3459012 --foreground 512 --amplitude \
    --rounds 2048 --block 16 --audit 10 --audit-every 64 --steps 5 --dt .285 \
    --order 2 --radius 1 --ridge .005 --data "$DATA" --out class-hmc
python "$HMC/reference/replay_tangent.py" --data "$DATA" --gpu class-hmc --out class-replay.json
```

The CPU control used 27,805.63 s including initialization on a shared
four-core allocation. A warm four-chain round averaged 13.543 s, with
13.007 s in CLASS and Cobaya. The worker CPUs also ran other research
jobs. The GPU [baseline](MIXED.md) used a T4 and its own host. The
wall times cannot isolate a hardware or library speedup.
