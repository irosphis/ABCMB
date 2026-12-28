# Which Planck spectra account for ABCMB's closer agreement with CLASS?

[Paired measurements](contrast.json) · [Rescoring code](contrast.py) · [Input spectra and timings](CHORD.md) · [Physical conventions](COMBINED.md#accuracy-reference-and-units)

**The ABCMB advantage in this comparison appears in TT, EE and TE separately.**
It survives a change of CLASS grid and removal of any one batch. The
largest absolute reduction in Plik distance is in TT. EE has the largest
ratio. These conclusions concern ten positions from two short trajectories
at the measured settings. The trajectories use the same nuisance parameters
across solvers at each position. They do not constitute a posterior sample.

## Spectrum differences in units of the data covariance

Use the same lensed spectra, full Plik TTTEEE, Commander TT and original
SimAll EE as in the [paired T4 run](CHORD.md). There is no lensing
reconstruction likelihood. The ABCMB variant is `host_fp32` with the
single chord preconditioner, FP32 Schur solves and FP32 radial table.
Its evolution state and physical equations use FP64. The DISCO reference
uses DISCO-EB 2.7.0 and DISCO-CMB 1.1.0 with the single-precision
modax kernel. These are the archived full forward spectra. No experimental
short CUDA trajectory contributes to the following measurements.

Hold the foregrounds and calibration fixed. Let $C$ be the CLASS spectrum
at one parameter point, and let $d$ be the solver difference in one chosen
spectrum above $\ell=29$, zero everywhere else. If $B$ maps the spectra
into calibrated Plik bins and $\Sigma$ is the data covariance, then the
quadratic Plik log likelihood gives

$$
D^2 = (Bd)^T\Sigma^{-1}(Bd)
    = 2\log L(C) - \log L(C+d) - \log L(C-d).
$$

The symmetric displacements cancel the linear term involving the measured
sky. This diagnostic isolates the impact of the spectral error with the
full covariance retained. The all-spectra result also agrees with an
independent midpoint evaluation to within $10^{-8}$ at each point.
The joint distance includes cross terms between spectra.

| RMS of D against tight CLASS | ABCMB | DISCO | DISCO / ABCMB | Smaller ABCMB distance |
|---|---:|---:|---:|---:|
| TT only | 0.353 | 0.707 | 2.01 | 10/10 |
| EE only | 0.099 | 0.268 | 2.70 | 10/10 |
| TE only | 0.196 | 0.305 | 1.56 | 10/10 |
| All three | 0.411 | 0.785 | 1.91 | 10/10 |

The next coarser CLASS grid gives joint distances of 0.416 and 0.769,
with the same ordering in every row at all ten points. The RMS distance
between the two CLASS refinements is 0.0294. **This measures closeness
to these CLASS outputs.** Differences in recombination, neutrino conventions,
grids and lensing remain. The experiment does not identify a single
physical reason for the gap or put a bound on the attainable accuracy
of either solver.

## Relative likelihoods

A constant offset cancels in parameter comparisons. For each solver set
$e_i=\log L_{\rm solver}(x_i)-\log L_{\rm CLASS}(x_i)$, now using
all three Planck components, and measure $e_i-e_j$ for pairs of positions.
The centered RMS across positions is the population standard deviation
of $e$. The RMS over all pairs is a deterministic rescaling of this
statistic. The pairwise counts describe where the ordering persists.

| Against tight CLASS | ABCMB | DISCO |
|---|---:|---:|
| Centered RMS, full Planck log likelihood | 0.267 | 0.662 |
| Centered RMS, Plik alone | 0.268 | 0.657 |
| Centered RMS, Commander alone | 0.00121 | 0.00371 |
| Centered RMS, SimAll alone | 0.00339 | 0.00493 |
| Centered RMS after removing one of five batches, range | 0.195–0.290 | 0.574–0.729 |
| RMS difference in log likelihood ratios, 20 within-chain pairs | 0.416 | 0.846 |

ABCMB has smaller absolute log likelihood ratio error for 37 of 45
pairs, including 15 of 20 within-chain pairs. The counts hold with
either CLASS grid. These pairs share positions and are highly dependent.
They give neither a significance test nor an HMC acceptance rate.

## Engineering implications

A useful target is to preserve this local agreement while reducing the
cost of the implicit stage solves and line-of-sight projection. The
[DISCO solver](https://github.com/cosmo-sims/DISCO-EB/blob/adb5458e68d74031578db55fc96005b789fc0e00/src/discoeb/solver/_solver.py)
already supports forward sensitivities and JAX transformations. The
[ABCMB HMC pilot](../projection/INTERIOR.md) provides a working way to
test approximate forces with full endpoint corrections. There is no
matched evidence that ABCMB wins in gradient accuracy, effective samples
per second or elapsed time at a given posterior error.

## Reproduction

Use the [paired run](CHORD.md#reproduction) output directory containing
`abcmb`, `disco` and `class` and the [Planck data](../README.md).
Run from `research/planck` with the CPU likelihood environment. The
script verifies the physical inputs, including reionization midpoints,
and checks the full scores against the archived results.

```sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python hmc/forward/contrast.py "$RUN" --data "$PLANCK_DATA" --output contrast.json
```
