# What it costs to differentiate a Planck score on one T4

[Bounded T4 pipeline results](BOUNDED.md) · [Problem and commands](DISCO.md) · [Numeric record](matched-summary.json) ·
[Force decomposition](FORCE-ORIGIN.md) · [CLASS resolution](../reference/RESOLUTION.md)

Eight different physical positions enter a call. They have six cosmological
and 21 nuisance coordinates. Both scores use lensed TT/TE/EE and the same
full Plik likelihood, Commander, tabulated SimAll and priors, with no
reconstruction data. A joint call includes the smooth force. It excludes
a separate optional SimAll secant and any HMC transition. Every row has
a fresh perturbation solve.

## 1. Physical and numerical work

Both programs integrate a hierarchy and project the resulting time-dependent
sources. In schematic notation,

$$
\Delta_\ell^X(k) = \int d\eta\, S_X(k,\eta)\,R_\ell^X[k(\eta_0-\eta)],
\qquad
C_\ell^{XY}=4\pi\int d\ln k\,\mathcal P(k)\Delta_\ell^X\Delta_\ell^Y .
$$

The theory and discretizations differ. In particular, DISCO evolves
background quantities internally, takes 164 wave numbers, saves seven
fields at 600 times, and has its own thermal, closure and lensing
treatments. This ABCMB build prepares HyRex and a background on the host,
uses 200 wave numbers and saves 25 fields at 500 times. The DISCO timer
gets ABCMB's reionization redshift and derivatives for free. This is a
conditional comparison of the two implementations on the same inputs.

Giving DISCO the same 200 wave numbers changes its warm joint evolution
time from 0.907 to 1.147 s. On that grid, ABCMB takes 5.688 s in FP64
and 2.542 s with the FP32 perturbation rewrite. The latter still costs
**2.22 times** the DISCO solve, almost the same as 2.21 for values only.
Wave count alone explains little of the end-to-end difference. The equal
wave grid still leaves different systems, controllers and emitted fields.
Only the native DISCO grid feeds its spectra.

## 2. Code paths

The [factorization](../projection/CHANNELS.md) expresses the wave dependence
of source weights separately from interpolated, time-dependent coefficients.
This moves repeated products outside the densest quadrature. It preserves
the moving mixed rule. Over 48 joint positions the largest absolute score
change was $1.37\times10^{-12}$ or less for both precisions. The FP32
perturbation run saw a relative spectral Jacobian RMS difference of
$1.70\times10^{-14}$ and zero SimAll changes. Its mean projection time
fell from 3.416 to 2.336 s.

The [FP32 perturbation rewrite](FP32.md) and the mixed radial/angular rule
change numerical predictions. Against FP64 with full projection, FP32 with
mixed projection changed nine SimAll bins in nine of 384 positions. Centered
log likelihood RMS was 0.02483, maximum absolute change 0.08978. The 95th
percentile scaled smooth force displacement was 0.02720. The 95th percentile
relative six-coordinate norm change was 9.09%. These are different metrics.
Use the cheaper force to propose moves and recompute the chosen reference
target for acceptance.

## 3. Optimization priority

Synchronized seconds per batch on four common warm batches after two
excluded calls. The columns between value and joint total break down
the **joint** time. Projection includes decoding and assembly in ABCMB.

| Implementation | Value total | Preparation | Evolution | Projection | Score | Joint total |
|---|---:|---:|---:|---:|---:|---:|
| DISCO FP32 | 0.118 | supplied / internal | 0.907 | 0.130 | 0.054 | 1.091 |
| ABCMB FP64, full | 5.006 | 2.172 | 5.688 | 8.455 | 0.071 | 16.386 |
| FP64, mixed | 2.008 | 1.704 | 5.677 | 3.495 | 0.072 | 10.948 |
| FP64, factored mixed | 1.791 | 1.700 | 5.685 | 2.317 | 0.063 | 9.764 |
| FP32, full | 4.316 | 1.853 | 2.542 | 8.252 | 0.067 | 12.714 |
| FP32, mixed | 1.447 | 1.975 | 2.537 | 3.416 | 0.070 | 7.999 |
| FP32, factored mixed | 1.332 | 2.346 | 2.567 | 2.336 | 0.063 | 7.313 |

The last row is 2.24 times faster than the first ABCMB row. Its remaining
6.22 s of excess joint time divides into 37.7% visible preparation,
26.7% evolution, 35.5% projection and 0.16% scoring, with rounding and a
small timing residual. This is an accounting of wall time, not a physical
attribution of background work to CPU or GPU. Even eliminating its entire
evolution cost could only improve this implementation by 1.54 times.
The [background integral rewrite](CELL-INTEGRALS.md), [shared radial
tables](SKY.md), [adjoint projection](../projection/ADJOINT.md) and
[overlap](ARCHITECTURE.md) address the larger combined cost. None is
included in this table.

## 4. Execution and scope

Cold calls include compilation and evaluation. Setup outside a call is
extra. Board peaks are sampled across each complete process. Workloads
per process differ. The expanded 46-batch means use 368 joint points.

| Process | First value, s | First joint, s | Warm joint, s | Board peak, MiB |
|---|---:|---:|---:|---:|
| ABCMB FP64 | 378.49 | 747.04 | 16.138 full, 11.259 mixed | 10,297 |
| ABCMB FP32 | 409.46 | 835.79 | 12.947 full, 8.095 mixed | 9,465 |
| DISCO | 27.84 | 1,149.07 | 1.099 | 12,415 |

On the 48 positions with both value and joint paths, the largest absolute
log likelihood difference between paths was 0.29616 for DISCO and 0.00542
or less for ABCMB. Twelve DISCO positions changed SimAll score, zero ABCMB
positions did. DISCO physical inputs matched exactly. Both the evolution
call and the projection batch layout differ between the two paths. This
measurement alone cannot separate them. Use the same evaluator at both
ends of a Metropolis test. Below, each method uses its **joint** output.

The first T4 allocation ran FP64 and DISCO at 86eb04435f86 successfully.
Its subsequent FP32 trace failed when a phase transition promoted a
loop carry. The retry at 3784b8eaa4ed restores the state dtype and runs
only the FP32 arm on another T4. Both have the same 15,360 MiB board
model, driver 580.82.07, package lock and fixture digest. The numeric
record keeps both exits. No timings from the failed trace are pooled.
CPU Cobaya with NumPy clipy replayed 2,448 scores with component errors
below $5.24\times10^{-12}$. Both likelihood paths use clipy.

## How the two predictions differ

The table uses 384 historical positions, 96 from each chain. Shifts are
paired importance estimates of the tighter CLASS mean minus the given
method's mean in historical posterior standard deviations. The uncertainty
column applies to tilt. The weight fraction measures concentration of the
source importance weights. It carries no MCMC convergence guarantee.

| Source | Centered RMS log likelihood | Weight fraction | $\omega_b$ | $\omega_c$ | $h$ | $\tau$ | $\ln(10^{10} A_s)$ | $n_s$ | MCSE of tilt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ABCMB FP64 full | 0.1663 | 0.994 | −0.021 | +0.051 | −0.068 | +0.004 | +0.024 | −0.039 | 0.009 |
| ABCMB FP32 mixed | 0.1493 | 0.995 | −0.017 | +0.057 | −0.070 | +0.005 | +0.025 | −0.042 | 0.008 |
| Conditional DISCO | 0.9248 | 0.295 | −0.011 | +0.015 | −0.091 | +0.029 | +0.018 | −0.245 | 0.075 |

Plik dominates the score residual. The [symmetric force decomposition](FORCE-ORIGIN.md)
on eight archived Jacobians assigns 96.56% of the signed FP64 discrepancy
to the likelihood response in TT between 500 and 1999. The independent
Jacobian-change term has norm 2.17% of the net difference. This argues
for investigating spectra first. It does not isolate a specific physical
approximation. The small RMS reversal between the ABCMB precisions can
arise from cancellation. The [numeric record](matched-summary.json)
includes absolute TE residuals and a normalization by the positive
TT/EE envelope to avoid singularities at TE zeros. None of these
numbers measures DISCO posterior sampling speed.
