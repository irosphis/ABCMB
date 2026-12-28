# What separates ABCMB from DISCO on a Tesla T4?

[Forward timing](projection/MOVING.md) · [Corrected HMC](TANGENT.md) · [CPU validation](reference/README.md) · [Chord solve](forward/CHORD.md) · [Independent CLASS comparison](forward/COMBINED.md) · [Solver profile](forward/README.md) · [Four-source prototype](operator/FEEDBACK.md) · [Local CUDA factorization](operator/LOCAL.md) · [HMC comparison](projection/INTERIOR.md)

**The [moving-grid FP64 projection](projection/MOVING.md) and warp
evolution took 1.984 s per forward pair on a T4.** Reusing a fixed FP32
radial table reduced the time to 1.306 s. These costs are 25.1 and
16.6 times the historical DISCO measurement, respectively. Changing
the radial table changes the numerical operator. The full HMC pilot
uses the moving grid at both endpoints and took 10.480 seconds per
warm two-chain round with derivatives.

[Fixed proposal forces](TANGENT.md) let a trajectory contain several
leapfrog steps but just one fresh physical solve per chain. A true
log likelihood and prior at the candidate determine the acceptance
test. The [CPU control](reference/README.md) independently solves for
the reionization midpoint from optical depth in CLASS.

## Previous CUDA results

The [adaptive CUDA path](forward/DEVICE.md) with both caches took
1.871 s for two cosmologies on a T4. The corresponding historical
DISCO time is 0.07888 s, a factor of 23.7. The [first CUDA HMC pilot](operator/device/README.md)
averaged 25.08 s over its last two rounds with the native radial projection
at both endpoints. The [warp-local benchmark](operator/device/LANES.md)
then reduced perturbation time on the same T4 from 1.410 to 0.874 s for
the primal and from 3.936 to 2.764 s with derivatives.

## Earlier JAX reference

In the paired T4 session preceding the adaptive CUDA work
ABCMB improved from 14.122 to 7.036 s and DISCO took 0.07888 s.
This is a 2.01-fold ABCMB speedup. The [full Planck HMC pilot](projection/INTERIOR.md)
took 49.67 s per two-chain round in an earlier run. That round
includes two new batched evaluations with derivatives and a Metropolis
decision per chain. The new forward timing cannot predict its speed.

![ABCMB forward costs and Planck accuracy on the same physical inputs](forward/chord.png)

## Where the time went

| Seconds per pair | ABCMB control | Fastest ABCMB | DISCO |
|---|---:|---:|---:|
| Background and transfers | 3.401 | 0.268 | Included with evolution |
| Perturbations | 7.793 | 6.387 | 0.0625 including background |
| Projection and lensing | 2.929 | 0.380 | 0.00883 |
| Forward | 14.122 | 7.036 | 0.07888 fused |

ABCMB's three stage calls were synchronized. DISCO's total was timed
separately from its split stages. The fastest variant in that session kept the
single chord preconditioner, moved the background to CPU, used FP32
Schur solves and reused the six-part FP32 radial table. Its equations,
controller and lensing stayed in FP64. Keeping FP64 linear solves and
the same cache took 8.384 s. All timings exclude compilation, which is
reported with [the four raw warm pairs](forward/CHORD.md).

The first [matched session](forward/README.md) had a 183-fold gap.
The [shared stage experiment](forward/COMBINED.md) cut the forward
time from 14.61 to 13.79 s in a different session. The 2.01-fold gain
above uses a fresh control on the same card as the single-factor run.
Combining ratios from different sessions would overstate the gain.

## What the comparison establishes

The ten physical inputs match. DISCO received ABCMB's derived
reionization redshift and skipped the inversion. The codes differ
in precision, grids, recombination and neutrino treatments and
numerical approximations. In [the common CLASS check](forward/CHORD.md#numerical-impact)
the centered RMS of Planck log likelihood differences was 0.267
for the fastest ABCMB variant, 0.662 for DISCO and 0.0225 for the
last CLASS refinement. The largest change from the ABCMB control to
the fastest path was 0.001565. All ten SimAll scores were unchanged
by that optimization. This is a local check. A speed ratio at equal
inference error remains unknown.

The [spectrum-by-spectrum comparison](forward/CONTRAST.md) uses the
full Plik covariance. ABCMB is closer to tight CLASS at all ten points
for TT, EE and TE separately. For the full Planck log likelihood,
ABCMB is closer on 37 of 45 pairwise differences. These are dependent
comparisons from two short trajectories. The ranking survives changing
the CLASS grid and removing any one batch from the centered RMS.

The [DISCO kernel](https://github.com/cosmo-sims/DISCO-EB/blob/adb5458e68d74031578db55fc96005b789fc0e00/src/discoeb/solver/_kernel.py#L519-L547)
uses modax to advance a trajectory's adaptive time loop inside a GPU
kernel and share background quantities with the perturbation block.
It uses sparse operations, Rodas5P and single-precision evolution.
The published sampling workload also differs from the two-chain
BlackJAX pilot. The [workload comparison](moments/README.md) and
[matched timing methodology](forward/README.md) keep these separate.

The ABCMB control advances groups of modes through Diffrax Kvaerno5.
JAX compiles the loop, but many reductions, solves, operations on
state arrays and saves remain separate device programs. A [device
trace](forward/profile.json) of one perturbation pair had 542,184
timed events, 46.1% below five microseconds. Their union covered 88.2%
of the time span. Eliminating idle gaps alone cannot account for the
difference. A fused implementation can also change how many operations
and global memory transfers are required.

## What changed in this fork

| Experiment | Control | Variant | Scope |
|---|---:|---:|---|
| [Compact histories](moments/README.md) | 1409 MiB | 635 MiB | JAX peak through first perturbation call |
| [FP32 Schur algebra](precision/README.md) | 8.219 s | 6.737 s | Forward perturbations per pair |
| [CPU background](forward/README.md) | 14.955 s | 11.666 s | Forward spectra per pair |
| [Shared implicit stages](shared/README.md) | 32.273 s | 27.391 s | Full gradient per pair |
| [Six-part FP64 cache](projection/README.md#bounded-allocations-for-fp64) | 6.220 s | 2.287 s | Spectrum stage with derivatives |
| [Six-part FP32 cache](projection/README.md#bounded-allocations-for-fp64) | 6.220 s | 2.030 s | Spectrum stage with derivatives |
| [FP32 interior forces](projection/INTERIOR.md) | 54.74 s | 49.67 s | Complete two-chain HMC round |

Rows come from separate controls. Multiplying these gains would count
some work twice. The FP32 options select explicit arithmetic boundaries.
A global FP32 cast underflows physical constants in the current units.
The FP64 cache alone achieves most of the spectrum-stage improvement.

![Costs per pair and per HMC round](projection/cost.png)

The paired pilot uses the full Plik TTTEEE, Commander TT and original
SimAll EE likelihoods. Lensing reconstruction is off. Both variants
use the shared implicit solver, six physical derivatives and 21 nuisance
parameters. In a round each chain makes one two-step proposal, followed
by one Metropolis decision. The old endpoint is cached. Each round
therefore requires two new batched gradient evaluations, four physical
points in total. Only the intermediate force uses the new radial table.
Both endpoint energies and forces use native projection. SimAll contributes
to both endpoint energies and is excluded from the force.

The reported round times include the HMC operations and synchronized
stage calls. The additional cache build and first differentiated call
cost 53.09 s. The pilot saved about 5.08 s per round after startup.
Two rounds per variant demonstrate execution and permit replay of
the decisions. They cannot establish ESS, parameter constraints,
convergence or a speedup to a fixed posterior uncertainty.

## What the evidence rules out

The [four-source decomposition](operator/FEEDBACK.md) reduces the
dense part of the scalar solve from 25 variables to four. For 2,000
stage matrices and five columns, the shared solver took 12.77 ms on
T4, the colored solver 17.35 ms and four sources 21.80 ms. On CPU
the ranking reversed. Grouping the derivative sources accelerated an
isolated CPU step with four cosmological derivatives by 1.35 times
and 1.67 times on repeat. The controller estimates differed. We
have no end-to-end GPU gain for this decomposition and keep it in
the research directory.

We also [implemented a fused CUDA trajectory](operator/TRAJECTORY.md)
on a fixed early grid. Using the same physical coefficients, 400
modes and twelve steps, JAX replay took 23.09 ms, twelve CUDA
launches took 7.71 ms and one launch took 7.56 ms. The launch count
across steps explained little of this difference. Rebuilding the
stage operators and their factors for each call raised the CUDA path
to 220.88 ms against 172.79 ms for the native shared steps. The
original prototype was slower overall. Preparing those factors separately
needed 211.49 ms and stored 588.43 MiB. The scripted comparison
checks every state and stage increment but does not run an adaptive
controller or differentiate the CuPy kernel.

The optimized forward experiment leaves 94.7% of the absolute
split-stage gap before projection. Even eliminating perturbations
entirely would leave 0.648 s of background and projection, over eight
times the fused DISCO budget. Replacing a dense inverse, increasing
chain count, or changing sampler alone cannot account for the measured
same-batch gap.

## Engineering priorities from the previous JAX baseline

[CUDA block-local factorization](operator/LOCAL.md) eliminated global
factor storage. For the same early segment it reduced time, including
field generation, to 64.54 ms against 170.61 ms for the shared ABCMB
solver in the same session. All 12 pairs improved. This is a fixed
schedule, and the embedded estimate differed by up to 8.36% relative.
Generating 11 physical fields in JAX still takes 42.19 ms. The [adaptive solver](operator/device/README.md) subsequently
implemented on-demand row generation, adaptive trials, switch handling
and saved times. The [angular cache](projection/MOVING.md) addressed
the second item below. The following costs describe the earlier
baseline and motivated those changes.

1. **Reduce repeated work in early perturbations.** The cached HMC
   round still spends 33.47 s on perturbations. The [accepted-stage
   census](operator/README.md) has 52.39% of stages in the 100-row
   regime. The seven-row late-time prototype accelerated one
   differentiated CPU step by 4.15 times. It covers 16.03% of accepted
   stages and its controller estimate needs trajectory-level checks.
   A GPU implementation needs a way to group compatible modes, handle
   stages that cross switches, and keep the sparse RHS, factorization
   and time iteration together without materializing full Jacobians.
2. **Separate the lensing recurrence from radial projection.** The
   six-part FP32 split still spends 0.309 s per pair in the spline
   and lensing code. That exceeds the measured entire DISCO forward
   pair. The geometry-only angular recurrence is a candidate for reuse.
   Its memory and derivative costs remain unmeasured.
3. **Compare at fixed accuracy.** The [ten-point comparison](forward/COMBINED.md)
   now includes three CLASS grids. Extend it to a wider parameter
   region and compare the score and force at fixed error.
   Only matched posterior runs with diagnostics can support a scientific
   throughput claim.

No DISCO code, external emulator or replacement lowE likelihood is
used inside the ABCMB inference path.
