# Independent CLASS evaluation and posterior diagnostics

[Model and score](control.py) · [CPU chains](chains.py) · [Numerical comparison](matched.json) · [Diagnostics](diagnose.py) · [Replay](replay_tangent.py)

[Four-chain mixed-precision run](MIXED.md) · [384 matched CUDA and CLASS replays](REPLAY.md)

The [independent four-chain Cobaya comparison](METROPOLIS.md) uses
the same physical priors as the [mixed CUDA run](MIXED.md). Its low
effective sample size limits what the posterior comparison can resolve.

## Specify the same inference problem

The CPU process uses Cobaya 3.6.2, CLASS 3.4.4.0 and the NumPy backend
of the pinned Cobaya clipy fork. The BlackJAX process uses the JAX
backend. Both use the [ESA baseline R3.00 data](../../README.md#setup)
for full Plik TTTEEE, Commander TT and SimAll EE. Both use lensed scalar
spectra with no extra lensing reconstruction data. This checks an
independent theory solution and the likelihood interface. The likelihood
implementations share clipy code. The check values packaged in the data
provide only a single additional test per component.

| Quantity | Setting |
|---|---|
| Geometry and expansion | Flat LCDM, uniform reduced Hubble parameter |
| Primordial power | Adiabatic power law, pivot 0.05 per Mpc, no tensors |
| Radiation | 2.7255 K, effective count 3.046 |
| Massive neutrino | One thermal species, 0.06 eV, temperature ratio 0.71611 |
| Helium mass fraction | Fixed at 0.2454006 |
| Recombination | ABCMB HyRex and CLASS HyRec |
| Reionization | Each code finds the midpoint from optical depth. Tanh exponent 1.5 and width 0.5, helium center 3.5 and width 0.5 |
| Nonlinear correction | Off |
| Spectra | Raw lensed TT, EE, BB, TE in squared microkelvin from multipole 0 through 2508 |

CLASS uses the residual radiation density after subtracting the
relativistic thermal contribution of the massive species. The [ABCMB
configuration](../boltzmann.py) uses the same early total. The
thermal histories, neutrino quadrature, reionization inversion, physical
approximations and integration grids differ numerically. The CPU
settings are in [config](control.py) and the results include a copy of
the CLASS options. In particular this is a separate comparison from
the [tight CLASS refinement](../forward/COMBINED.md), which fixes the
midpoints derived by ABCMB.

The six independent uniform bounds in the order
$\omega_b,\omega_c,h,\tau,\ln(10^{10}A_s),n_s$ are
$[0.015,0.030]$, $[0.06,0.20]$, $[0.50,0.90]$, $[0.01,0.15]$,
$[2.70,3.40]$, $[0.85,1.10]$. There is no acoustic-scale prior.
[The nuisance manifest](../../nuisance.json) defines 21 sampled variables
and all fixed foreground parameters. On the CPU side these are checked
against Cobaya. The internal prior includes the shared calibration once,
and the only external prior is the joint SZ Gaussian on
$A_{\rm kSZ}+1.6A_{\rm tSZ}$ with mean 9.5 and standard deviation 3.
[The GPU score](../../target.py) implements these terms once without
normalizing constants. The sampler separately adds its transform
Jacobian. The reference metric affects proposals only.

## Ten points with the same physical parameters

All [positions](../stage/points.json) precede this comparison. For
each point the reference code first feeds a saved ABCMB spectrum to
Cobaya. The maximum absolute differences in log likelihood relative
to the saved GPU components were $2.96\times10^{-12}$ for Plik,
$2.85\times10^{-14}$ for Commander and $5.69\times10^{-14}$ for
SimAll. The difference in physical log priors (Cobaya minus the GPU
score) was $-8.41207798209148$ with a range of $5.33\times10^{-15}$.

When CLASS solves for the spectrum as well, the ABCMB minus CLASS
total log-likelihood difference has mean -0.15677 and centered RMS
0.22145 over these ten points. The corresponding Plik differences
span -0.41907 through +0.30204. Commander varies between +0.02157
and +0.02538 and SimAll between 0 and +0.00648. These are local tests
of the earlier adaptive CUDA solver. See [the separate moving-grid
comparison](../projection/MOVING.md) for the change in the endpoint
implementation. A constant log-density offset cancels in Metropolis
ratios. The varying part can shift posterior inferences.

## Reproduction

Use Python 3.12 in research/planck. The CPU environment must be a
separate process from the JAX likelihood. Building classy requires
a C++ compiler and OpenMP. Use the [setup](../../README.md#setup)
to verify and extract the data. Set PLANCK_DATA to its absolute path.

~~~sh
python -m venv .class-env
.class-env/bin/python -m pip install -r hmc/reference/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CLIPY_NOJAX=1
.class-env/bin/python hmc/reference/control.py --data "$PLANCK_DATA" \
  --out class-points --supplied "$MATCHED"
for i in 1 2 3 4
do
  .class-env/bin/python hmc/reference/chains.py --data "$PLANCK_DATA" \
    --metric "$METRIC" --chain "$i" --out chains --count 4200 >"chain-$i.log" 2>&1 &
done
wait
unset CLIPY_NOJAX
~~~

Omit --supplied to regenerate CLASS point spectra alone. MATCHED holds
seed.npz and the four matched spectra from a [run_forces pilot](../projection/MOVING.md#reproduction).
Set METRIC to that pilot's metric.npz with the default 0.35 diagonal
floor. The script replaces the floor and adds one positive optical-depth
entry to the proposal precision. No extra optical-depth term enters
the posterior. Cobaya uses a fixed proposal with block weights 1 and 2
for the six cosmological and 21 nuisance parameters, respectively. Each
process has a distinct seed. The requested count is in stored Cobaya
records. The chain weights restore rejections before analysis.

In the [JAX environment](../TANGENT.md#reproduction), set CHAIN to the
output of run_tangent.py. Generate aggregate diagnostics with

~~~sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu
python hmc/reference/diagnose.py --gpu "$CHAIN" --cpu chains --out analysis
python hmc/reference/replay_tangent.py --gpu "$CHAIN" --data "$PLANCK_DATA" \
  --out analysis/replay.json
~~~

The analysis uses the common prefix within each ensemble, drops the
first quarter and takes a multiple of four observations for even
split chains. It reports folded rank-normalized split R-hat, bulk and
tail ESS, mean MCSE, lag-one autocorrelation, equal-tail intervals and
the full correlation matrix. Comparisons combine independent Monte
Carlo standard errors in quadrature. The correlation uncertainties use
the influence function of Pearson's correlation. Reported warm times
exclude the first two rounds of each JAX session. Total times include
initialization but a reused pilot has its own cost.

The CPU replay rebuilds keys, momenta, coordinate transforms, ratios
and all Metropolis draws. For saved audit spectra it also recomputes
components and the table indices, executes independent position and
momentum updates and checks the reverse path. Removing SimAll in the
replay changes only a local decision at a fixed start and proposal.
This counterfactual is not a new chain.

## Draw paired marginal contours

After running diagnose.py with both chain directories, use the pinned
reference environment with NumPy, SciPy and Matplotlib.

~~~sh
python hmc/reference/contours.py results/gpu --second results/cpu \
  --out results/planck --draft
~~~

Pass the two filename prefixes produced by diagnose.py. Use --draft
for incomplete runs. The PNG and PDF show the six shared cosmological
coordinates. The CSV includes means, standard deviations, five quantiles,
rank diagnostics, mean MCSE and lag-one autocorrelation for all 27
parameters in physical units. The figure scales the baryon density
by 1000 for readability. The CSV leaves it unchanged.

The one-dimensional display uses a Gaussian kernel of width 0.18
sample standard deviations. Each two-dimensional histogram is smoothed
by a Gaussian with covariance 0.24 squared times the sample covariance.
Contour thresholds accumulate density in decreasing order to enclose
68% and 95%. The range for integration covers every sample plus a
kernel margin. Only the display window is cropped. All estimates,
diagnostics and CSV values use the retained draws without smoothing.
The plot's diagnostic extrema are over the six cosmological coordinates.
Inspect the joint diagnostics before interpreting a comparison.
