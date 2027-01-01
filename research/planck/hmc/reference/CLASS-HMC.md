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

## Higher resolution independent chains

The estimates above use the original CLASS grid. To give the Markov
chain the same tightened numerical settings as the fixed-position
test, select `--reference-level tight`. The three named levels
use [one set of numerical overrides](../forward/class_anchor.py).
No densities, neutrino settings, priors or likelihoods are changed.
The finer levels bind their name and all override values to the
checkpoint. Resuming a base chain with a different grid fails.

The [driver](tight_chains.sh) uses the same verified fixed expansion
as the base control. The expansion is used to propose moves. The
acceptance test always uses CLASS and all three original Planck
terms, including the SimAll lookup. The sampler draws its own
momenta from seed 3161509 in four chains. The initial positions are
recomputed. The output directory can be resumed with the same command.

~~~bash
bash "$HMC/reference/tight_chains.sh" "$DATA" "$CONTROL_PYTHON" "$ANCHOR" class-tight 640
python "$HMC/reference/replay_tangent.py" --data "$DATA" --gpu class-tight --out replay-tight.json
~~~

Here `$ANCHOR` is a directory containing the matching `anchor.npz` and
`summary.json`. The option named `--gpu` in the replay tool selects
the BlackJAX file format. Both programs run on CPU. Use the original
JAX driver environment, a separate CLASS Python executable and the
environment variables listed below. For posterior comparisons discard
the first quarter of each chain and retain repeats. The resolution
label is propagated into plots and summaries.

## Joint check of independent means

[Chain comparison](chain_contrast.py) also checks the retained data against
all stored means, quantiles and marginal standard deviations. Supply one
prefix per independent run. The corresponding files are the JSON statistics
and NPZ with samples in retained round, chain, parameter order. Each row
includes repeats after a rejection. Use different seeds. Use the paired
estimator for a common-random-number experiment.

~~~bash
python -m reference.chain_contrast abcmb/direct class/tight analysis/contrast --plot
~~~

The CSV reports differences in the order first minus second. The JSON
includes marginal ESS-based Monte Carlo standard errors and uncertainties
for the 15 cosmological correlations. To check a direction that crosses
several correlated parameter axes, divide each chain into blocks of $b$
successive retained rounds. Let $m_j$ be the six-dimensional physical
mean of block $j$ and let $K$ include blocks from all chains in one run.

$$
 V_b=\frac{1}{K(K-1)}\sum_{j=1}^K(m_j-\bar m)(m_j-\bar m)^T,\qquad
 D_b^2=(\bar m_A-\bar m_B)^T(V_{b,A}+V_{b,B})^{-1}(\bar m_A-\bar m_B).
$$

The default lengths are 8, 16 and 32 rounds. Each must divide the retained
length exactly. Changing units from $h$ to $H_0$ leaves the distance
unchanged. The covariance estimate requires blocks long enough to cover
autocorrelation and enough blocks to estimate all 21 distinct entries.
Compare all lengths and inspect convergence. A six-dimensional Gaussian
with known covariance has mean squared distance six. Here the covariance
is estimated and the solvers use distinct numerical approximations.
Treat the distance as a diagnostic and avoid a nominal significance test.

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
