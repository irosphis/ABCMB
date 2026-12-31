# Parallel output of the adaptive recombination history

[Implementation](thermal_dense.py) · [Tests](test_thermal_dense.py) ·
[Paired histories](thermal_lu_replay.py) · [Device comparison](thermal_device_replay.py) ·
[Earlier thermal measurements](THERMAL-DEVICE.md)

## Why this changes the work

In the pinned HyRex model the four implicit phases (He II, two-photon,
effective multilevel atom and three-level atom) request equally spaced
outputs in log scale factor. Diffrax normally runs an inner loop at
each accepted step. The loop visits all remaining output times covered
by that step. Under a vector map, a group must handle the largest
number of writes in **any** active lane before proceeding to the next
step. In a stiff system that number differs across cosmologies.

Keep Kvaerno3, the error tests, the VeryChord iteration, pivoted small
linear solves and the original event functions. For each phase let
$b_0 < b_1 < \dots < b_m$ be the accepted knots. Store the dense
interpolation data for these steps. Evaluate all requested times
$t_0,\dots,t_{n-1}$ together after the event.

For each step end $b_j$ with $j \geq 1$, compute
$u_j=\#\{i:t_i\leq b_j\}$. Scatter $j$ into slot $u_j$ of a zeroed
integer array with a maximum reduction, ignoring $u_j=n$. The
inclusive prefix maximum is

$$
r_i=\max(\{j:b_j<t_i\}\cup\{0\}).
$$

Use segment $[b_{r_i},b_{r_i+1}]$. A request exactly at a step
endpoint belongs to the interval on its left, as in the original
loop. The uniform spacing gives an index estimate. Compare the actual
floating point knots on both sides to handle roundoff near equality.
The test includes adjacent representable numbers, repeated indices
and infinite padding. Diffrax performs the same cubic Hermite
evaluation on the selected interval. Samples beyond the last accepted
knot are padded with positive infinity, matching the arrays consumed
by the next HyRex phase. The phases remain sequential. No cross-chain
averaging, shared step-size decision, or extrapolation is involved.

The local phase adapter reuses four Python methods with a private
binding of the solve function. It checks both original module hashes
and the installed version. Imported HyRex modules and ordinary
instances remain unchanged. This experiment covers the pinned
linear-physics value computation. The tests also exercise the JVP
on two small event problems with moving save grids.

## Measurements on the CPU

The [two-row replay](thermal-saves-pairs.json) covers 72 pairs from
the held-out chain population. Only the save schedule changed. The
ratio of native time to deferred time had paired median 0.943
(pair-resampling interval 0.915–0.979). Deferred writes won 20 of 72
pairs. All 28,800 RSA cuts, starting states and all 72,000 output times
were identical. The largest coefficient-table change divided by one
plus the absolute original value was $3.36\times10^{-17}$ or smaller.

In the [joint replay](thermal-saves-host.json) the two-thread producer,
wide vector map and wide map with deferred interpolation visited all
six orders twice. One further 16-position group supplied cold timings.
For 16 rows, deferral reduced the number of compiled while operations
from 25 to 21. The compiler's temporary estimate rose from 27,743,248
to 44,143,376 bytes. The paired speed ratio through perturbation input
encoding was 1.67 against the original wide schedule, winning 11 of
12 groups. The two-thread pair producer and deferred map each won
six times against each other. All 41,600 cuts matched.

These runs shared an AMD EPYC 9V74 host with other CPU compilation
jobs. Wall times fluctuated considerably. The comparisons support
testing the batched algorithm on the accelerator. They do not establish
a throughput improvement for whole trajectories.

## Scheduling across two cores

[The worker implementation](thermal_workers.py) splits a group of
16 into two maps of eight. The two threads advance independently,
concatenate pairs in chain order and reuse the existing two-buffer
producer interface. Each thread still waits for its slowest lane.
This option applies only to value calculations at the physical
endpoint. A frozen force needs no fresh thermal derivatives.

In the [two-core host test](thermal-workers-host.json) both producers
use Saha panels, local opacity integration and pivoted LU. For each of
12 warm groups we alternated ABBA with BAAB and averaged each method's
two calls. Time through packing fell from a median 228.29 to 152.23 ms
on this EPYC host, with median paired speed ratio 1.552 and 10 wins.
The new setup took 82.03 seconds versus 66.85 for pairs. Across
38,400 mode boundaries the start values and RSA cuts were identical.
The largest scaled table change was below $1.13\times10^{-11}$.
The option `--thermal-batches` requires the shared-grid endpoint,
`--panel-opacity` and `--thermal-lu`. Each worker must take an even
number of rows. The endpoint record saves the width separately from
the worker count. The unmodified pair schedule remains the default.

## Fresh derivatives need a different schedule

The [72-pair force test](thermal-forward-host.json) propagates three
physical directions through recombination, restores the optical depth
seed at reionization, and evaluates all four columns at the perturbation
input. Amplitude and tilt first enter the later power integration.
The 16-chain fresh-gradient sampler uses two CPU threads over two
pairs in each four-position group.

Comparing one pair at a time, the production mapped response took
268.55 ms versus 739.34 ms for the vectorized dense response with
local LU. The latter won 5 of 72 pairs. The paired median speed ratio
was 0.389 (resampling interval 0.321–0.486). The maximum scaled change
in background derivatives was $2.27\times10^{-10}$ or less. All
start times, RSA cuts, their tangent columns and initial states
matched. The source times including their derivatives changed by at
most $4.98\times10^{-12}$ in the same scale.

To separate two changes, a [three-way comparison](thermal-forward-cost.json)
fixes pivoted LU, the derivative rule and all external inputs. It uses
12 further timed pairs from the same file in six balanced orders twice.
The worker executable is compiled ahead of the timing loop.
This run used different CPU scheduling and contention. Compare within
each experiment.

| Recombination schedule | Warm median, ms | Compiled while operations | XLA temporary bytes |
| --- | ---: | ---: | ---: |
| Mapped pair | 127.89 | 24 | 37,308,496 |
| Vectorized pair | 812.65 | 23 | 36,494,160 |
| Vectorized pair with parallel interpolation | 237.93 | 19 | 36,938,336 |

In all 12 comparisons, removing the per-step output loop sped up
the vectorized path (paired median 3.46 times). It still lost to the
mapped path in 11 of 12 cases. With two rows, vectorization couples
the completion times of the adaptive loops, adds a batch axis on
top of the forward directions and has few rows to amortize the work.
Static loop counts and allocation estimates alone are poor predictors
of runtime. The fresh physical force keeps the mapped path.

## Separate stage experiment

[Three explicitly scheduled implicit stages](thermal_stages.py)
use the original Kvaerno3 tableau, one Jacobian initialization at
the second stage, and the same nonlinear solver and embedded error.
The first stage has zero diagonal and uses the previous final slope
when allowed. The original generic stage loop is replaced by three
specialized calls. On [72 pairs](thermal-stages-host.json), the
paired median speed ratio was 0.923 (0.867–1.019), with 29 wins.
All RSA cuts matched. Maximum scaled change in the coefficient
table was below $10^{-11}$. Given the inconclusive runtime result
this remains an isolated control, excluded from the device and
sampling comparisons.

## Reproduction

Use the [locked environment](cu13.txt), module paths from [RUN.md](RUN.md)
and [held-out positions](PRIMARY-REPLAY.md). Keep CPU thread pools
at one thread per numerical library. Timers synchronize device results.
The warm comparisons exclude compilation.

~~~bash
export JAX_PLATFORMS=cpu MODAX_TARGET=cpu JAX_ENABLE_X64=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m modax_pe.thermal_lu_replay positions.npz saves thermal-saves-pairs.json
python -m modax_pe.thermal_lu_replay positions.npz stages thermal-stages-host.json
python -m modax_pe.thermal_lu_replay positions.npz forward thermal-forward-host.json
python -m modax_pe.thermal_response_cost positions.npz thermal-forward-cost.json
python -m modax_pe.thermal_device_replay positions.npz thermal-saves-host.json --groups 12 --compare-saves
python -m modax_pe.thermal_workers positions.npz thermal-workers-host.json
export JAX_PLATFORMS=cuda,cpu MODAX_TARGET=cuda
python -m modax_pe.thermal_device_replay positions.npz thermal-t4.json --groups 12 --compare-saves
~~~

## Two cores on the Colab host

[Recorded trials](workers-colab.json) · [Device comparison](THERMAL-DEVICE.md#colab-experiment-on-the-t4)

On the two-core Xeon the independent two-worker version reduced median
elapsed time for a group of 16 through packing from 414.09 ms to
274.98 ms. It won all 12 warm groups. Averaging the two repetitions
per method in each group gave a paired median speed ratio of 1.518
with a 95% group-resampling interval of 1.494 to 1.666. Setup increased
from 47.60 to 63.22 seconds. All 38,400 start and RSA cut values
matched. The maximum scaled coefficient change was 1.13e-11 or less.
This comparison changes both batch width and dense output schedule.
Both versions use the same local LU and opacity cells. The times
exclude device transfers and subsequent calculation of perturbation
inputs.
