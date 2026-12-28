# Independent perturbation step refinements on one Tesla T4

[Numerical tables](grid-t4.json) · [GPU driver](evolution.py) · [Band calculation](../modax_pe/bands.py)
· [384-position endpoint comparison](../reference/REPLAY.md)

This test keeps the ABCMB equations, species, time-dependent coefficients,
wavenumbers, output times, full double-precision projector and original
Planck 2018 likelihood fixed. It changes the integration of the same 103
perturbation states. It uses the cooperative CUDA implementation of both
methods. The original upstream Diffrax code is a separate control.

## Conditions

Each batch contains two distinct cosmologies, each with 200 modes and
500 output times. The five batches are the ten inputs in the
[physical fixture](../stage/points.json). Each entry is the median
synchronized time in seconds over four warm batches. The first batch
includes the first launch and is recorded separately. Each warm batch
uses different physical inputs. The execution order is reversed on
batches three and four. Background, projection, likelihood and JIT
initialization are excluded from these kernel times.

The nominal maximum step is 0.03 in log scale factor. Level two uses
0.015 and 0.2 times both tolerances. Level four uses 0.0075 and 0.04
times both tolerances. The trial budget is increased proportionally.
Only the phase-dependent variant permits larger early steps. The
baseline tests approximation flags inside the RHS. The aligned methods
advance exactly to each active boundary and propagate the moving times.
The four variations in the ODE are in omega_b, omega_c, h and tau.
The projected score also includes log amplitude and spectral index.
The raw lowE table is present in likelihoods and absent from the force.

## Results

Use aligned, level-four Rodas5P as the internal reference R4. All log
likelihood distances are on the ten positions, with shared priors. The
force column gives the largest RMS change among the six physical
directions after applying the coordinate scales in the fixture. The
last column is the centered RMS of the log likelihood difference to
the independent CLASS run at the same coordinates.

| CUDA method | Value, s | Value + four columns, s | Max absolute log likelihood change vs R4 | Scaled force vs R4 | RMS to CLASS |
|---|---:|---:|---:|---:|---:|
| Kvaerno5 baseline | 0.888 | 2.775 | 0.15201 | 0.21649 | 0.22157 |
| Kvaerno5 aligned, register factors | 0.652 | 2.178 | 0.15741 | 0.23056 | 0.21813 |
| Rodas5P aligned, register factors | 0.466 | 3.652 | 0.01809 | 0.02123 | 0.27094 |
| Rodas5P phase-dependent ceiling | 0.389 | 3.108 | 0.01807 | 0.01946 | 0.27072 |
| Kvaerno5 level two | 1.206 | 3.975 | 0.00729 | 0.01051 | 0.26541 |
| Rodas5P level two | 0.837 | 6.733 | 0.00267 | 0.00473 | 0.26669 |
| Kvaerno5 level four | 2.290 | 7.593 | 0.00032 | 0.00051 | 0.26752 |
| Rodas5P level four | 1.572 | 13.092 | 0 | 0 | 0.26763 |

All ten methods, including the two storage controls in the JSON file,
completed every trajectory. The shared process used 5014.18 MiB at
the JAX allocator peak. The setup before the measurements took 104.86 s.

The speed ranking differs for forward and joint calculations. The
nominal aligned Kvaerno5 is fast with four columns, but its difference
from R4 is greater than the other aligned family's. The two refined
families agree tightly. This agreement checks time integration only.
They share the background, physical equations, approximations,
projection and Planck data handling.

For the nominal aligned Kvaerno5 the two terms in
$\ell_{\rm CLASS}-\ell_K =
(\ell_{\rm CLASS}-\ell_{R4})+(\ell_{R4}-\ell_K)$
have a sample correlation of -0.809. Their partial cancellation makes
the nominal Kvaerno5 likelihood look closer to CLASS. Increasing its
accuracy removes much of that cancellation. Selecting a solver only
by closeness to CLASS at nominal tolerances would therefore be misleading.

## Temperature from multipole 1000 through 1499

The [matched posterior replay](../reference/REPLAY.md) found a measurable
n_s contribution in this band. Here, its largest absolute D-ell change
is 0.000228 square microkelvin for level-four Kvaerno5 against R4 and
0.778 for CLASS against R4. The centered RMS Plik contributions in
this band are 0.000057 and 0.13060 respectively. The difference between
the two nominal aligned Rodas5P ceiling rules changes the entire log
likelihood by at most 0.00138. Refining time steps alone cannot account
for the residual to CLASS. This test cannot distinguish a background
error from a difference in the physical approximations, the wavenumber
integral or the angular projection.

All spectra were projected with a common double-precision configuration.
The band contributions use the two endpoint gradients of Plik and
its quadratic dependence on spectra at fixed nuisance parameters. The
maximum absolute residual when summing the bands is below 8e-12.
Individual band attributions may depend on the path through correlated
spectra. The ten fixed positions are a numerical control. Posterior shifts
require a separate representative sample.

## Reproduce

For the GPU call use the CUDA setup in [the benchmark instructions](README.md).
Use the independent CLASS controls described there. From the HMC directory
set the repository root, Planck directory, HMC directory and forward
directory on the module path. POINTS holds the ten CLASS point files.

```bash
export PYTHONPATH="$PWD/../../..:$PWD/..:$PWD:$PWD/forward"
JAX_ENABLE_X64=true JAX_PLATFORMS=cuda,cpu python forward/evolution.py "$OUT" --refine
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python forward/grid_check.py \
    "$OUT" "$POINTS" "$DATA" detail.json
python forward/grid_summary.py detail.json summary.json
```
