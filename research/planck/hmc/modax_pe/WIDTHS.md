# Direction grouping, phase storage and full Planck scores

[Two-row controls](T4.md) · [Host checks](HOST.md) ·
[Measured times and counters](widths-stages.json) ·
[Score differences](widths-residuals.json) ·
[Physical endpoint measurements](widths-live.json)

## Setup

This experiment used a fresh Colab Tesla T4 with 15,360 MiB and
driver 580.82.07. The [solver revision](https://github.com/irosphis/ABCMB/tree/1d15b73db47eef107e252b67a1e0db48014cfa0a/research/planck/hmc/modax_pe)
ran without a local ABCMB patch. We verified all 93 entries in
[the runtime lock](cu13.txt) against the installed packages. The fixed
0.03 maximum step uses [one generated line](step_limit.py) in an isolated
copy of modax 0.9.0. The first [T4 comparison](T4.md) also measured the
unmodified library.

The primary inputs are the [same two cosmologies](../stage/points.json).
Each has 200 physical modes with a 103-component scalar hierarchy,
500 output times and 25 retained fields. A joint solve returns the
primal and four physical derivatives of the full history for baryon
density, cold dark matter density, reduced Hubble parameter and optical
depth. The projector also handles the primordial amplitude and tilt.

The CUDA and four-direction modax controls each matched the full-history
SHA-256 digest from the earlier run on all 14 inputs. Those comprise
one primal pair, twelve pairs for physical secants and one joint pair.
The two-row CUDA times changed from 0.4602 to 0.4603 seconds for the
primal and 3.6191 to 3.6304 for the joint solve. The corresponding
modax times changed from 1.2915 to 1.3006 and 16.3872 to 16.3572.
The [digest and sampled history comparisons](widths-matching.json)
record each test separately. Timings are medians of three warm,
synchronized calls unless otherwise specified. All measurements below
use double precision except the explicitly identified arithmetic test.

## Why more work can finish sooner

In [groups.py](groups.py), a mode with four sensitivity columns is
assigned to one, two or four threads. This follows the grouping strategy
of modax for a reader with a precomputed upstream table. Each thread
carries the same primal state and a subset of directions. The shared
recombination history is computed once for each cosmology. Each copy of
a trajectory performs its own step control and sparse factorization.
The code checks that the primals and counters of the copies agree
exactly within a given grouping before combining derivative columns.

| Columns per thread | Trajectory copies | Total threads before padding | Blocks of 32 | Registers per thread | Local bytes per thread | Two-row joint, s |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 400 | 13 | 255 | 79,472 | 16.357 |
| 2 | 2 | 800 | 25 | 255 | 56,304 | 7.902 |
| 1 | 4 | 1,600 | 50 | 255 | 42,272 | 5.226 |

One column per thread makes enough blocks to reach all 40
multiprocessors of this T4. It also reduces thread-local storage,
although the register count remains at the limit. These observations
are consistent with less serial work inside a thread and more
parallelism across the device. They do not identify separate causal
contributions from memory latency, scheduling and arithmetic. The
one-column experiment performs 832,052 joint step attempts including
copies, compared to 208,012 with four columns. The measured speedup
is 3.13 at two cosmologies despite the repeated work.

The scalar reverse test contracts the same history statistic as in
the previous comparison. With one column per thread the result from
`modax.by_forward_mode(independent_rows=True)` differed from a direct
contraction by at most 1.12e-16. This test establishes the consistency
of the contraction. It does not make the factor of 3.13 a benefit of
the wrapper. The speedup comes from changing the solver layout.

## Eight-row memory

In the first experiment the eight-row joint modax call failed while
requesting 5,317,555,968 bytes. To test the cause, we compiled the old
and new programs on the same T4 with identical input arrays. We
executed only the new program. Four physical regimes still have
separate specialized kernels. The [phase loop](evolution.py) carries
the terminal state, accumulated fields, counts and validity between
regimes through `jax.lax.scan`. Its switch keeps the physical regimes
static inside each branch. The large temporary history produced by
a regime can now be released before starting the next regime.
Every physical row and time sample is retained. There is no split
into successive batches of fewer cosmologies.

| Layout | XLA unrolled, GB | XLA phase scan, GB | Sampled peak, MiB | Joint seconds for 8 |
|---|---:|---:|---:|---:|
| Four columns | 5.318 | 2.452 | 9709 | 19.179 |
| Two columns | 6.822 | 2.823 | 8807 | 10.901 |
| One column | 7.818 | 3.055 | 8273 | 10.105 |
| One column, reduced late systems | 7.921 | 5.381 | Incomplete | Out of memory |

Only the temporary allocation appears in the first two columns.
Arguments add 216,881,920 bytes and the output adds 800,102,424
bytes in each case. Board samples are taken every 250 ms and can
miss short peaks. Wider kernels also have more per-thread storage.
Each process may retain allocations from previous calls. The three
successful eight-row runs reproduced the counters on the two common
rows. The largest relative L2 difference in any common history column
was below 1.0e-14.

## What is saved by reducing late systems

During a physical interval a row $y_i'=0$ has
$y_i(t,p)=y_i(t_{\rm in}(p),p)$. The value and its derivative can be
carried from entry, including the boundary correction. An active
equation might still depend on that value. [The code](frozen.py)
checks the dependencies and passes the required constants to the
remaining equations. It does not drop a moment because its current
amplitude is small. The times of UFA, EFA and RSA are unchanged.

With $m$ active components the full RMS error uses the same sum of
squares over $m$ nonzero entries but divides by 103. We scale the
remaining error weights by $\sqrt{m/103}$ so the smaller RMS has
that value in exact arithmetic. The factorization and reductions are
different floating-point operations. They can change an adaptive step.

| Regime in this run | States | Packed LU entries | Jacobian colours | Joint attempts per copy | Local bytes per thread |
|---|---:|---:|---:|---:|---:|
| Before UFA | 103 | 597 | 20 | 103895 | 42272 |
| UFA | 103 | 597 | 20 | 1092 | 42272 |
| EFA | 34 | 177 | 14 | 62135 | 16080 |
| RSA | 7 | 38 | 6 | 40882 | 3368 |

The [structural analysis](widths-sparsity.json) uses the modax sparse
direct solver with AMD ordering. The first two regimes used the union
pattern. The alternative early layouts in that file were not timed in
this run. The last two regimes account for 49.5% of attempts per copy.
At two rows the joint median drops from 5.226 to 2.400 seconds.
The independent-row wrapper around the same history statistic took
2.375 seconds and agreed with the explicit contraction to 1.12e-16.
That timing measures a scalar history derivative, before the projector.

The reduced layout failed at eight rows with directions. The failed
allocation was 5,381,210,488 bytes. This solver revision first fills
the frozen fields for each copy in a full padded history, then merges
derivative copies and selects interior times. It saves arithmetic in
the ODE kernel but adds a large scratch array to the history reader.
The [follow-up](WIDE.md) changes this order. It also changes the
allocator and includes the physical projection. Use the compiler's
allocation estimates to separate the layout effect from the allocator.

## Throughput

Times below are seconds per batch for evolution alone. Each batch
contains distinct cosmologies. The CUDA and full-state layouts use all 103 equations.
The three full-state modax forward measurements are replicates because
a primal call has no direction grouping. Only one is shown.

| Method | 1 row | 2 rows | 4 rows | 8 rows |
|---|---:|---:|---:|---:|
| CUDA forward | 0.241 | 0.460 | 0.870 | 1.720 |
| modax forward | 1.269 | 1.301 | 1.386 | 1.567 |
| modax forward, reduced | 0.574 | 0.596 | 0.641 | 0.749 |
| CUDA joint | 1.864 | 3.630 | 7.021 | 13.976 |
| modax joint, four columns | 16.079 | 16.357 | 17.122 | 19.179 |
| modax joint, two columns | 7.592 | 7.902 | 8.776 | 10.901 |
| modax joint, one column | 4.767 | 5.226 | 6.667 | 10.105 |
| modax joint, one column, reduced | 2.072 | 2.400 | 3.330 | Out of memory |

On this T4, the cooperative CUDA implementation is fastest at one row
for both measurements. At two rows it still leads in the forward case.
At four rows the reduced modax layout leads for both, with 1.36 times
the forward throughput and 2.11 times the joint throughput of CUDA.
This comparison alone says nothing about the number of transitions
a Markov chain needs to draw a useful sample.

## Numerical checks

The [paired records](widths-matching.json) separate numerical changes
from changes in batch size. Among the 400 physical modes, changing
four directions per thread to two or one changes the counters on
14 and 13 modes respectively. The largest relative L2 difference
over sampled joint history columns is 3.57e-10 and 1.21e-6 respectively.
With one direction, reducing late systems changes counters on 15
modes. Total attempts per copy fall from 208013 to 208004. The largest
sampled joint relative L2 difference is 1.20e-6 or less. These tests
motivate the comparison at the level of spectra, likelihoods and
physical gradients below.

The same physical inputs give a much tighter comparison after
projection. The following differences are candidate minus reference.
The table uses the two joint calls, with shared lensed projection,
Plik TTTEEE, Commander TT and the raw SimAll EE table. There is no
lensing reconstruction likelihood. The force column uses the six
scaled smooth derivatives of [the original test](T4.md). It excludes
SimAll, whose value is included in the likelihood columns.

| Change | Log likelihood 1 | Log likelihood 2 | Largest relative norm of the force change |
|---|---:|---:|---:|
| CUDA to reduced modax | +0.001868 | +0.002183 | 0.002345 |
| Four columns to two | +2.04e-11 | +5.09e-11 | 1.27e-11 |
| Four columns to one | +5.91e-11 | +8.92e-12 | 1.16e-11 |
| One column to one with reduced late systems | +1.84e-11 | -8.01e-12 | 2.60e-11 |
| Four columns to one with reduced late systems | +7.75e-11 | +9.09e-13 | 1.45e-11 |

For the last change the largest absolute differences in the TT, EE,
BB and TE joint spectra were below 6.07e-10, 1.07e-12, 1.81e-13
and 4.50e-12 in square microkelvin for D-ell. The largest absolute
change of a scaled nuisance gradient was below 2.04e-12. Across
28 scored rows including the displacements and the repeated joint
centres, the maximum absolute log likelihood change was below 1.05e-10
and every raw lowE score was identical. These are comparisons of the
two implementations on the same small set of inputs. They do not bound
the common integration error or a shift of the posterior.

For reduced modax, the centered secant minus the computed derivative
of the smooth score, in the fixed scaled coordinates, is shown below.
The first point is the centre of all these displacements. The header
gives half steps in units of each parameter's scale.

| Parameter | 0.4 | 0.12 | 0.04 |
|---|---:|---:|---:|
| omega_b | -5.571e-4 | -8.962e-4 | -9.740e-4 |
| omega_c | +1.441e-3 | +2.141e-4 | -2.399e-4 |
| h | +2.144e-4 | +2.444e-6 | -1.414e-5 |
| tau | +7.159e-3 | +5.832e-4 | -1.103e-5 |

The baryon residual increases as the half step decreases. This
previously observed behavior remains after changing the layout.
The [switch analysis](SWITCHES.md) discusses changes of discrete
RSA index. The score comparison controls for a different source of
error from automatic differentiation.

## Single-precision control

The original four-column reader with single-precision modax arithmetic
and LU took 0.290 seconds per two-row forward evolution. Its matched
double-precision time was 1.301 seconds. At the two primary positions,
the changes in log likelihood were +0.01384 and -0.02920. The largest
absolute change was 0.04433 across all 26 forward rows, including the
displacements. SimAll was unchanged at all 26. The primary maximum
TT and TE differences in D-ell were 0.1255 and 0.00736 square
microkelvin respectively.

The associated joint call failed on 278 of 400 trajectories after
a median of 21.06 seconds. There is no valid throughput, spectrum or
gradient for that call. The [exponent-range analysis](PRECISION.md)
explains the binary mask and the separate CUDA test. This failure
precludes using this single-precision setup for physical HMC forces.
Neither clock nor inference experiments use it.

## From 27 parameters to the posterior

The [physical driver](benchmark_live.py) makes a new CPU background and
HyRex solution on each call. It transfers the required arrays, runs
the perturbations and computes lensed spectra, Plik TTTEEE, Commander
TT, raw SimAll EE and the priors. The joint path also returns six
physical spectral derivatives and the 27-dimensional gradient of the
smooth part of the posterior. No solver histories are read from disk
in the timed calls. All calls are synchronized.

Both rows use a 0.03 step ceiling in Rodas5P. The modax row has one
derivative per thread and reduced late states. Native means the
original ABCMB clock for that method.
Shared means that a modax Tsit5 block constructs a single conformal-time
table for each cosmology. Both implementations share that table across
all its modes. The numerical boundary and transfer costs are included.

Model setup took 103.95 s for CUDA and 105.83 s for modax. These costs
are separate. The native forward call precedes the joint
call. Shared-clock tests follow both. The first-call column includes
execution, tracing, compilation and opportunities to reuse prior code.
The JAX column is the allocator's high-water mark in that process.
The sampled board column includes non-JAX allocations and is specific
to the time interval of the call series. These are in MiB.

| Evolution | Clock and task | First, s | Warm median, s | Warm range, s | Sampled board peak, MiB | JAX peak, MiB |
|---|---|---:|---:|---:|---:|---:|
| CUDA | Native, forward | 86.29 | 1.601 | 1.565–1.739 | 4545 | 2811 |
| CUDA | Native, joint | 177.99 | 6.220 | 6.217–6.458 | 8651 | 4212 |
| CUDA | Shared, forward | 41.07 | 1.744 | 1.579–1.756 | 8651 | 4212 |
| CUDA | Shared, joint | 91.60 | 6.294 | 6.263–6.572 | 8651 | 4212 |
| modax | Native, forward | 96.27 | 1.866 | 1.723–1.873 | 5115 | 2811 |
| modax | Native, joint | 328.11 | 5.011 | 5.008–5.168 | 10277 | 4212 |
| modax | Shared, forward | 46.75 | 1.721 | 1.714–1.743 | 10277 | 4212 |
| modax | Shared, joint | 86.59 | 5.035 | 5.032–5.037 | 10277 | 4212 |

The next table uses the **last warm call** in each series. These are
separately synchronized stage times in seconds. The previous table uses
medians over three calls including the likelihood and bookkeeping.
Adding these columns will not reproduce those medians.

| Evolution | Native task | CPU background | Perturbations | Projection |
|---|---|---:|---:|---:|
| CUDA | Forward | 0.252 | 0.465 | 0.875 |
| CUDA | Joint | 0.614 | 3.639 | 1.946 |
| modax | Forward | 0.239 | 0.603 | 0.872 |
| modax | Joint | 0.635 | 2.407 | 1.948 |

At these two positions the two Rodas5P backends reproduced the
corresponding staged likelihood components and forces exactly on the
native clock. The full modax joint call took 19.44% less time than
CUDA and its throughput was 1.241 times higher. The final warm modax
joint call spent 2.407 seconds on perturbations, 1.948 seconds on
projection and 0.635 seconds on the host producer and transfers.
Compared to CUDA, the absolute saving is concentrated in the
perturbation solver. The projection is now a substantial part of
the total time. CUDA still wins the two-row forward comparison.

The first modax joint call cost 150.12 seconds more than the first
CUDA joint call. The warm saving is 1.209 seconds per call. Using
the measured medians, it takes about 125 additional calls to recover
the initial difference. This estimate uses the joint series alone
and assumes stable times after the first call. It excludes setup
and cannot predict the cost of a newly compiled sampler.

The shared clock reported 541 loop iterations per cosmology in the
recorded calls. On the CUDA path it changed the two log likelihoods by +0.001589
and -0.000419. With modax perturbations these changes were +0.001587
and -0.000423. Relative physical force changes were 0.266% and 0.624%
or less. The shared clock lowered one forward median and raised the
other. The two joint medians rose by 1.20% and 0.48% respectively.
These small timing differences and three warm calls give no clear
reason to replace the ABCMB clock. The host and GPU operations in
this comparison are sequential. Overlap would require separate work.

## What failed and what to keep

The final upstream direct control exited with code 1. Its adapter
called the pinned `evolution_one_k` without first probing the Jacobian
structure. Line 663 of the pinned `perturbations.py` rejected the call
during tracing. The [stage control](T4.md) did perform this probe.
There is no upstream direct timing in this experiment. The overall
suite returned 3. The single-precision joint failure and the missing
eight-row reduced joint solve above are preserved in the results.
Only complete, valid calls contribute to comparisons.

A separate CPU Cobaya process [rescored](../reference/verify_saved.py)
134 saved rows, including the two complete direct methods. Maximum
absolute discrepancies for Plik, Commander, SimAll and the prior were
4.10e-12, 8.53e-14, 2.85e-14 and 8.89e-16 or less. Cobaya also ran
clipy. This verifies component wiring and normalization on the same
sky, with no independent verification of the likelihood tables.

The T4 results support keeping the cooperative CUDA implementation
for forward-only work and for an independent numerical comparison.
Use modax with one column and reduced late systems as the candidate
for small batches of physical derivatives. Keep the ABCMB physics,
the handling of moving approximation boundaries, the projection and
the exact likelihood correction. Delegate sparse solves and the local
forward derivatives to modax and Enzyme. The comparison so far favors
the native ABCMB clock for simplicity. These timings cannot determine
the effective samples per second of either sampling strategy.

## Reproduction

Use the [widths workflow](README.md) at the solver revision listed
above in an empty directory. The cached data must include the full
Plik TTTEEE, Commander TT and SimAll EE likelihoods. The diagnostic
archive includes all measured process exits, the successful posterior
rows, telemetry, launch settings, package pins, the common point pair
and the scripts for the history checks. The actual balance on Colab
fell by 2.26 compute units including installation and data transfer.
