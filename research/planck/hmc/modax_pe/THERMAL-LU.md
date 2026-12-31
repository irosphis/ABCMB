# Specialize the recurrent CPU chord solves

[Linear solver](thermal_lu.py) · [Paired replay](thermal_lu_replay.py) ·
[Pivot and derivative checks](test_thermal_lu.py) ·
[Opacity schedule](THERMAL-VALUES.md) · [Driver](RUN.md)

## Where the time goes

The [32-chain sampler](BATCHED-CHAINS.md) can keep the T4 busy while
two host workers produce the next sixteen thermal histories. Once the
GPU passes through one such group in about 0.74 s, the observed 0.78 s
CPU production time limits throughput. Increasing the number of CUDA
threads cannot reduce work inside the CPU loop.

An exploratory split of the FP64 host producer on an AMD EPYC 9V74
gave medians of 1.0 ms for the pair's parameters, 12.2 ms for the
expansion and rate inputs, 54.6 ms for mapped recombination, and
10.4 ms for reionization and the remaining background. This probe
used Saha panels and opacity cells. Splitting the stages adds dispatch
and synchronization. The whole-program timings below are the basis
for comparison.

## The linear algebra

HyRex 0.2.0 uses Diffrax Kvaerno3 and a VeryChord nonlinear iteration.
During the helium and two-photon phases its per-point state has one
coordinate. In the coupled hydrogen phases the state has two, $x_e$
and $T_m$. The real linear systems in this iteration are tiny even
when the background outputs and the subsequent perturbation hierarchy
are large.

For a stage residual $F$ and a fixed linearization $J$, the correction
solves $Jd=F$. A scalar correction requires one division. For two
coordinates permute the two equations, putting the larger absolute
first-column entry first. Write

$$
 PJ=\begin{pmatrix}a&b\\c&e\end{pmatrix},\quad
 PF=\binom{u}{v},\quad
 l=c/a,\qquad q=e-lb .
$$

Lineax initialization computes the permutation and factors once per
linearization. Each further correction is

$$
 d_2=(v-lu)/q,\qquad d_1=(u-bd_2)/a.
$$

A tie keeps the original row order. There is no determinant cutoff,
diagonal shift or finite substitute for a singular solve. The pinned
Lineax implementation reports a nonfinite solve. It differentiates
the linear solve using $J\dot d=\dot F-\dot J d$. For a transposed
system we factor $J^T$ directly. The tests exercise changing pivots
within a batch, a singular matrix, JVPs and VJPs of the linear system.
These tests do not imply reverse-mode support for the full adaptive
thermal integrator.

The specialization is local to a new rate instance. It preserves the
ODE right-hand sides, interpolation tables, Kvaerno3 tableau, step
controller, events and save grids. It requires the pinned atomic model
and FP64. The installed HyRex package is unchanged. Each branch of the
paired comparison uses the same prefix and quadrature schedule.

## Reproduction

With the [locked packages](cu13.txt), set the same module paths as for
the sampler. Use the physical [held-out population](PRIMARY-REPLAY.md)
with 36 blocks of 32 rows. The replay takes one previously selected
pair per 16-position group. It cycles through all 32 chain indices.

~~~bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MODAX_TARGET=cpu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for schedule in native opacity tangents
do
  python -m modax_pe.thermal_lu_replay positions.npz "$schedule" "lu-$schedule.json"
done
~~~

Each arm receives one cold call. For the 72 subsequent pairs, execute
both arms twice in alternating ABBA and BAAB order. Timings end after
all output arrays are ready. Compare backgrounds and the packed
perturbation inputs outside the timed interval. The paired ratio divides
the two-trial average for the control by the two-trial average with the
specialized solver, at each pair. The intervals resample those pairs
with replacement. They describe timing variability on this machine.

## FP64 host result

The machine was an AMD EPYC 9V74 with a four-core CPU time quota. Each
timed invocation completed two histories. The tangent case uses the
physical force's Saha panels, both four-node cell integrals and the
[delayed fourth seed](thermal.py). It includes the full four-direction
response. The matched native pair uses neither quadrature change.

| Schedule | First calls, s (A / B) | Median pair, ms (A / B) | Median A/B (95% interval) | B faster |
| --- | ---: | ---: | ---: | ---: |
| [Native values](lu-native.json) | 52.43 / 52.78 | 67.29 / 63.10 | 1.089 (1.060–1.130) | 55/72 |
| [Opacity cells](lu-opacity.json) | 54.89 / 53.50 | 60.52 / 53.84 | 1.166 (1.107–1.233) | 59/72 |
| [Four tangents](lu-tangents.json) | 107.39 / 98.27 | 155.15 / 157.68 | 1.012 (0.976–1.105) | 38/72 |

First calls include tracing, compilation, cache effects and execution.
The paired median and the ratio of marginal medians need not agree.
There is a benefit for values on this CPU. The tangent interval
includes one, so the new switch is confined to the acceptance producer.

| Maximum scaled difference¹ | Native values | Opacity cells | Four tangents |
| --- | ---: | ---: | ---: |
| Background values | 8.45e−9 | 4.20e−16 | 4.78e−16 |
| Background tangents | — | — | 8.97e−14 |
| Coefficient tables including any requested tangents | 6.53e−17 | 6.53e−17 | 3.80e−14 |

The host outputs are not byte-identical. The full background includes
auxiliary quantities beyond those used to build the perturbation
tables. In each experiment the starting times, radiation streaming
cuts, initial conditions and source times agreed exactly across
144 cosmologies. The replay stops at the perturbation inputs. It gives
no direct measurement of a Planck score, a GPU sampling speedup or
an effective sample count.

¹ The scale is $1+|x_{\rm control}|$ at the same entry.
