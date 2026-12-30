# Precision and quadrature in 32 physical Planck chains

[Moving control](ROUND-PIPELINE.md) · [Radial quadrature](COMMON-VALUE.md) ·
[Evolution precision](REGIME-PRECISION.md) · [Paired numerical study](../projection/COMMON-GRID.md) ·
[Sampling code](run_split.py)

The fastest trial took **2.1935 seconds per round** for 32 independent chains
on one Tesla T4, versus **6.1124 seconds** on the moving FP64 grid.
The speed ratio for warm proposals is 2.79. Charging the derivative pilot,
startup and compilation to each run gives a ratio of **1.89** in minimum
bulk ESS per second over the 27 parameters. Only the moving run uses the
original finite quadrature. The four experiments below it have separate
numerical targets and must stay separate in posterior products.

## Fixed workload

Each chain made 384 proposals. We discarded 96 draws per chain, leaving
9,216 samples per arm. Every proposal includes a new direct ABCMB solve
and a fresh lensed sky at the specified precision. The fixed pilot gives
an affine approximation to the force. The decision uses the full Plik
TTTEEE, Commander TT, unmodified tabulated SimAll EE and all priors.
No lensing reconstruction is included. A separate Metropolis update
uses the retained sky for 18 foreground coordinates.

The 32 rows run as two groups of 16 with overlapping background production.
The comparison checks the same initial metric, origin, pilot, RNG keys
and momenta for all five runs. Once decisions differ, actual inputs to
later solves can differ. Use the [fixed-position experiment](REGIME-PRECISION.md)
to isolate numerical changes from trajectory divergence.

## Cost and diagnostic checks

The FP32 table option also changes the two radial matrix products.
DSS keeps the early perturbation kernel double and runs the two later
kernels in single precision. SSS runs all three in single precision.
Background interpolation grids, transfers between phases and lensing
retain FP64 data. The new storage constructor applies to DSS and SSS.
The comparison against the previous compact control also changes the
ODE kernel. The accompanying storage study isolates the construction
change at fixed FP64 evolution.

| Grid and evolution | Warm s / 32 | Session s | Accepted / 12,288 | Worst R-hat | Min bulk / tail ESS | Bulk ESS/s with pilot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moving FP64 | 6.1124 | 2,839.8 | 9,515 | 1.00779 | 3,115 / 1,844 | 0.955 |
| Rescaled FP64 | 4.1492 | 2,165.5 | 9,529 | 1.00775 | 3,155 / 1,792 | 1.220 |
| Rescaled, FP32 tables | 3.4371 | 1,893.4 | 9,529 | 1.00775 | 3,155 / 1,792 | 1.363 |
| FP32 tables, DSS | 2.8199 | 1,700.4 | 9,519 | 1.00762 | 3,166 / 1,797 | 1.492 |
| FP32 tables, SSS | 2.1935 | 1,387.8 | 9,521 | 1.00773 | 3,262 / 1,861 | 1.803 |

Session time runs from the start of the sampler process to the last
sample. The final column adds 421.17 seconds for a separately prepared
derivative bank. Colab allocation, dependency installation, pilot position
collection and subsequent audits are outside those times. The minimum
bulk ESS per second for SSS rises to 2.351 if the bank already exists.
These are separate T4 allocations with one run per configuration.

| Grid and evolution | Board peak MiB | JAX peak MiB | JAX live after last block MiB |
| --- | ---: | ---: | ---: |
| Moving FP64 | 5,081 | 2,812 | 1,762 |
| Rescaled FP64 | 14,211 | 8,746 | 4,775 |
| Rescaled, FP32 tables | 14,211 | 6,189 | 3,256 |
| FP32 tables, DSS | 9,239 | 6,014 | 3,559 |
| FP32 tables, SSS | 8,967 | 5,926 | 3,559 |

Board telemetry includes reserved allocator space. It is sampled,
whereas the JAX high water mark comes from the allocator at block
boundaries. The first compact run illustrates why reporting only
one of these can hide a substantial change.

## What changed in the posterior?

The two table precisions gave the same 12,288 orbit decisions and
the same 12,288 foreground decisions for FP64 evolution. Against the
compact FP64 evolution control, DSS changed 28 orbit decisions and
24 foreground decisions. SSS changed 220 and 262, respectively.
From moving FP64 to SSS the counts were 234 and 303. These are
comparisons of matched chain IDs at the same iteration, including
propagated differences from earlier moves.

For each chain, average the retained SSS minus moving-FP64 differences
over time and divide by the sample SD of the moving control. The
table gives the mean across the 32 paired chains. The estimated
standard error is their sample SD divided by the square root of 32.
It is conditional on the shared pilot, initial positions and precision
policies. The small measured shifts warrant further use of SSS in
exploration. The residuals for cold matter density and tilt are large
enough relative to their paired errors to keep the precision label.

| Parameter | Change in control SD | Paired standard error |
| --- | ---: | ---: |
| Baryon density | −0.00177 | 0.00287 |
| Cold matter density | −0.00813 | 0.00328 |
| H0 | +0.00598 | 0.00320 |
| Optical depth | −0.00186 | 0.00320 |
| Log primordial amplitude | −0.00205 | 0.00397 |
| Scalar tilt | +0.00750 | 0.00285 |

No radial fallback occurred. Reversing the final block in each run
produced no lowE mismatches. Maximum absolute reverse log-ratio
errors were below 0.000017. A separate CPU Cobaya/clipy run rescored
3,152 saved skies per arm. The largest component error over all five
runs was below 6.4e-12. This checks the wrapper at fixed input spectra.
The [CLASS comparisons](../reference/PHYSICAL-PAIRS.md) address
the larger uncertainty in the theoretical spectra.

## Reproduction and owner archives

Use [the invocation](REGIME-PRECISION.md#optional-hmc-trials) with seed
728391. The first three arms used [8231f8c](https://github.com/irosphis/ABCMB/tree/8231f8c2f32861ef9f58910297dcf881f53fd711).
The two phase trials used [0641fa6](https://github.com/irosphis/ABCMB/tree/0641fa6f87a066056f09ba15e5d99931921d9438).
Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` and allow a 0.90 memory
fraction on T4 for the common-grid runs. Full commands, telemetry
and numeric output are in the private project Drive.

* [Moving control](ROUND-PIPELINE.md#kernel-semantics)
* Rescaled FP64. [Part 1 of 5](https://drive.google.com/file/d/1Rv4TKo0or3bjDn2fwNj3lbJPb8NQyMbO/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1krUQTKiKnDXX_HHYRgU4Z7vX7V6JW5j-/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1zMlYe9ncICeA793rVzbPXjr7sq0xQ-Pc/view) ·
[Part 4 of 5](https://drive.google.com/file/d/11WNyNBhFq2kztTxCxWsUzneBQV9xVlB_/view) ·
[Part 5 of 5](https://drive.google.com/file/d/1M7j_1Uq90Lad9MhEccwJL763qpSFlAFu/view)
* FP32 tables. [Part 1 of 5](https://drive.google.com/file/d/1QrilkBgaE5zNAiH3JlWCJ1Fr5m4O5izL/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1EMDMJ_RH0kdnd3XVQbB5E2VPD5upWg2s/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1CdLnC1IPz78DSZMVyZIV357qyLVhTSWj/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1nFyqP9KSAehNxe5-pYbPwldjqOdUyTSi/view) ·
[Part 5 of 5](https://drive.google.com/file/d/1eWaoHY2rADFpqRF4_AyU4MFrG2Ydc3qL/view)
* DSS. [Part 1 of 5](https://drive.google.com/file/d/1vI3JBmUaRSEhgEq1hJGNBWhb70ieuGVI/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1I9ZZ_1CgB4SKrVQxSxsSMoNTylZ6eqj9/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1S_iMf63ApN7kgV7RNIwf3GfbgGppj7Ax/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1uXK5_TNehuuIO78OYyJD-maukuUR5qEz/view) ·
[Part 5 of 5](https://drive.google.com/file/d/176qkct5t6feS9LjAx_WvUSEG6y4GbDhw/view)
* SSS. [Part 1 of 5](https://drive.google.com/file/d/1_i7VKR0t4qCjnIRg7YNdv5NXQyf-0PmR/view) ·
[Part 2 of 5](https://drive.google.com/file/d/10t3CYOaydh6sDjUa7_zP6UFRRn97abwb/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1UKKgWLpSGG6OagKbzpUtEGrXVEpWQDKX/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1CDVbJd2MmgDyAqCG0S57vCYO49GOQwFx/view) ·
[Part 5 of 5](https://drive.google.com/file/d/1wfbT9_G1ZxvjMOZgs8XN6u0bgUNJ676p/view)
* [SSS diagnostic contours](https://drive.google.com/file/d/1u0vxc_n4KHkyMuzXzTjZ31KTC40yCsP5/view) ·
[SSS overlay against CLASS](https://drive.google.com/file/d/11mnZCMXnLRLsEod4uKhOw4xvQfMG6-Ju/view)

## Combining SSS and the independent foreground pool

[SSS pool corner](https://drive.google.com/file/d/1_pM6RZgHVq4l71Ot6dZOiVICcOS4vttL/view) · [CLASS overlay](https://drive.google.com/file/d/1CYd5aJDGoi7pd3zd9yLoNqHU9x7jydnk/view) ·
[Selection and detailed balance](MULTIPLE-TRY.md)

Add `--multiple-try` to the SSS command. The control and this trial
used the same revision `0641fa6`, seed, metric, pilot and 32 start
states. Each took 384 transitions per chain with 96 discarded. Both
SSS runs used rescaled FP32 products and single-precision ODE kernels.
All cosmological positions received the full three-component Planck
test. Each endpoint used a separate numerical solution. Both proposals
used the affine response of a frozen pilot for the force.

| Quantity | First valid | Multiple try |
| --- | ---: | ---: |
| Warm seconds per 32-chain round | 2.1935 | 2.1882 |
| Elapsed sampler seconds | 1,387.81 | 1,402.54 |
| Maximum rank split R-hat | 1.00773 | 1.00799 |
| Thermal SZ bulk / tail ESS | 3,343 / 1,861 | 7,713 / 8,032 |
| Minimum joint bulk / tail ESS | 3,262 / 1,861 | 3,258 / 2,806 |
| Minimum bulk ESS per second | 1.803 | 1.786 |
| Minimum tail ESS per second | 1.029 | 1.539 |
| Sampled board peak in MiB | 8,967 | 8,967 |

The ESS rates charge 421.17 s of pilot construction to each run.
The limiting tail changed from thermal SZ to cold matter density.
Minimum tail ESS per second rose by 50% and minimum bulk efficiency
fell by 0.9%. HMC accepted 9,515 of 12,288 proposals. The foreground
move accepted 12,053. For the same attempted HMC transitions,
removing SimAll would have changed 3,047 decisions.

The multiple-try run passed the joint cuts at every measured prefix
from round 360. Its 9,216 retained samples gave a Hubble mean of
67.336 and SD 0.621 km/s/Mpc. Across the six cosmological parameters
the largest absolute mean difference from the first-valid trial was
0.0113 ± 0.0093 SD for log amplitude. The last 256 reverse trajectories
gave zero SimAll mismatches and maximum log-ratio discrepancy 1.05e-5.
The Monte Carlo comparison uses the shared chain IDs. The retained
trajectories differ. A separate CPU process checked 3,152 likelihood
inputs within 6.60e-12 per component. No proposal needed the
out-of-range moving-grid fallback.

Owner archives

[Part 1 of 5](https://drive.google.com/file/d/1HkXx5aqCQZeARbYZqWWRS5qVfMQbcdnz/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1SxB7knjAaroxjI4gTKeZSp2ajy4SMHK4/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1epDlWBdb3F3GyvZggN1Wsvz9fWfc7bT6/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1P7Vbw69-VuYOOkt4sNdtYAfp_WAmw4Ki/view) ·
[Part 5 of 5](https://drive.google.com/file/d/1kp7LXgH25Jm1g3Y7rLoAHzsvzLYrOt5B/view)
