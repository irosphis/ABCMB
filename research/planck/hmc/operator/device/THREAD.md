# Independent trajectories on CUDA

[Generator](thread.py) | [Integrator](thread.cu) |
[PCR controls](thread_pcr.cu) | [Benchmark](../../forward/independent.py)

DISCO-EB 2.7.0 uses modax 0.9.0. Its perturbation launch assigns one
trajectory to a thread and keeps the adaptive step loop on device. See
discoeb/solver/_kernel.py and modax/_generated.py. The ABCMB warp
implementation assigns one 128-thread block to each trajectory.
The experiment below tests that design difference inside ABCMB. All
equations, time tables and coefficients come from this repository.

## Four implementations

Each case advances the same two sets of 200 physical modes. They share
the FP64 background table, starting times, tolerances, aligned events,
Rodas5P tableau, trial controller, error normalization, dense extension
and 25 output moments. This is a forward-only experiment. Production
tangents and sampling use the cooperative kernel.

| Name | Threads per mode | Time evolution | Stage inverse |
| --- | ---: | --- | --- |
| warp | 128 | all 103 rows | warp PCR and pivoted Woodbury core |
| complete | 1 | all 103 rows | serial PCR and pivoted Woodbury core |
| pcr | 1 | active rows | serial PCR and pivoted Woodbury core |
| sparse | 1 | active rows | generated sparse LU with static ordering |

Compare warp and complete for the cost of thread cooperation and its
implementation, including reduction order and register layout. Compare
complete and pcr for the effect of dropping zero slopes, then pcr and
sparse for the linear solve. The T4 batch scaling experiment repeats
the same physical pair at widths 4, 8 and 16. These runs measure kernel
occupancy and throughput. The repetitions are not posterior draws.

## Why it is safe to omit a frozen slope

On a fixed physical interval, write the system in active and frozen
coordinates. With time $x=\ln a$ it satisfies

$$
 \frac{d}{dx}\binom{y_a}{y_f}
 =
 \begin{pmatrix} A(x)&B(x)\\0&0\end{pmatrix}
 \binom{y_a}{y_f}.
$$

All frozen rows have zero slope, including the fixed-time derivative
of their field. Induction over the stages gives $K_{i,f}=0$. Therefore
only $I-\gamma h A(x_n)$ needs to be factored. The active right-hand
side still includes $B(x)y_f$ and the time derivative includes
$B'(x)y_f$. The normalization remains 103 in the error norm. The
dense output returns the saved frozen values. Intervals stop exactly
at transitions. Deleting frozen contributions to the metric or massive
neutrino fluid would give a different physical model.

The active dimension is 100 before the massive fluid switch, 34
after it and 7 after radiation streaming. The first layout retains
15 extra massless rows during the short interval between the two
fluid thresholds. At the first switch the massless hierarchy has
already stopped evolving those rows.

## Sparse factorization

Generate the possible nonzeros of the tridiagonal and four outer
product terms. Each elimination selects the remaining row with the
smallest product of incoming and outgoing counts, breaks ties by
degree and index, and records every fill entry. The generated code
stores 463, 171 and 37 coefficients for the three active layouts.
The sparse experiment uses no numerical row swaps. It rejects tiny
or nonfinite pivots and invalid histories. Pivot growth remains a
possible failure mode away from the checked inputs.

## Host and compilation checks

The host C++ harness used two complete ABCMB inputs, including
the physical time tables. It compared against a separate Thomas and
pivoted four-row implementation at the same accuracy. All 400 modes
in each of the three scalar builds completed all 500 output times.
The NVRTC 12.9 sm_75 compiler figures refer to one thread. Actual
driver memory residency must be measured separately.

| Variant | Trials | Relative history norm | Largest relative mode norm | Registers | Stack bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| complete | 209024 | 2.81e-8 | 1.37e-7 | 128 | 34736 |
| pcr | 209028 | 2.53e-8 | 1.36e-7 | 132 | 33792 |
| sparse | 209053 | 2.84e-8 | 1.49e-7 | 255 | 14800 |

For an independent algebra check, run pytests/test_thread_solver.py.
It forms the field of a known vector and asks each factorization to
recover the vector over four physical regimes. For the GPU comparison,
add `--independent results/thread` to the evolution command in
[the benchmark instructions](../../forward/WORKLOAD.md). It runs
alternating warm passes and saves the two lensed spectra per method
for common-input scoring. The clock and trajectory probes require
CuPy. Neither replaces a production solver by default.

## Arithmetic of the scalar trajectory

The standalone experiment also compares two single-precision variants
of the generated sparse solver. Pass the same independent-output option
as above. No sampler or derivative implementation uses these kernels.
Only the field, including the hierarchy constants and the values read
from the interpolated table, the sparse system, the state, and the
stored stage increments are lowered in both variants. In sparse_mixed,
the Rodas combinations involving the A, C and D coefficients accumulate
in FP64. In sparse_fp32 these combinations also use FP32. The time
variable, table interpolation before casting, event search, dense
polynomial evaluation and error accumulation stay in FP64. The norm
uses rounded states and increments. The two precisions can therefore
choose different time meshes.

| Sparse solve on host | Trials over 400 modes | Relative history norm | Largest relative mode norm | Registers | Stack bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP64 | 209053 | 2.84e-8 | 1.48e-7 | 255 | 14800 |
| Mixed | 209035 | 4.16e-6 | 1.93e-5 | 255 | 7344 |
| FP32 | 209176 | 1.23e-5 | 3.00e-5 | 255 | 7344 |

All 500 output times were present for every trajectory. The comparator
was the independent host solver above. NVRTC compilation for sm_75
gave the resource counts. GPU runtime and likelihood effects must be
measured separately.

The synthetic radiation-streaming case with k = 0.05 contains inverse
fourth powers of k. At the fixed test seed its infinity condition number
is about 812,000. In FP32 it has an absolute recovery error of 7.51e-5
and a scaled residual of 1.48e-9. The test builds the matrix by applying
the field to each basis vector, measures the residual in double precision
and also checks recovery with a condition-aware bound. The FP64
recovery test keeps the original tolerance. A small residual alone
cannot guarantee accurate state recovery.

## T4 measurements at four widths

[Timings and Planck scores](thread-t4.json) | [CPU rescoring](../../reference/score_independent.py)

The fastest layout depends on batch width. A block of four warps
wins for 2, 4 and 8 skies. A single thread per mode wins at 16.
Even the serial sparse FP64 solver overtakes the cooperative solver
at that width. The second comparison isolates an important part of
the crossover from arithmetic precision.

These are median seconds for the perturbation kernel alone. Four
synchronized warm calls alternate launch order after one first call
per method and width. They use a Tesla T4 with 15,360 MiB, driver
580.82.07, CuPy 13.6.0 and JAX 0.8.1. Each sky has 200 independent
wave modes. Widths above two tile the first pair. The code checks
equality across repeats. Only the original two skies enter projection
and Planck scoring.

| Method | 2 | 4 | 8 | 16 | Largest absolute log likelihood difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four warps, FP64 | 0.45667 | 0.86554 | 1.69952 | 3.35397 | 0 |
| Serial PCR, full | 8.13977 | 7.79158 | 8.76212 | 10.97128 | 1.70e-9 |
| Serial PCR, active | 3.22437 | 3.04858 | 3.47655 | 4.39815 | 1.79e-9 |
| Serial sparse, FP64 | 2.29883 | 2.11341 | 2.25212 | 2.66484 | 1.20e-9 |
| Serial sparse, mixed | 2.03496 | 1.88237 | 2.08280 | 2.39190 | 5.85e-4 |
| Serial sparse, FP32 | 2.02005 | 1.84907 | 2.05603 | 2.34870 | 1.24e-2 |

With 400 modes and 32 threads per block the serial kernel launches
only 13 blocks on 40 streaming multiprocessors. At width 16 the
same kernel launches 100 blocks. For the cooperative solver the
number of blocks grows from 400 to 3,200. Its throughput changes
from 876 to 954 modes per second. The mixed sparse solver goes
from 197 to 1,338. These counts limit the hardware available at
small widths. They do not determine achieved occupancy.

Reusing time coefficients and truncating the active linear system
still leaves substantial work per thread. The sparse FP64 kernel
uses 255 registers and 14,800 local bytes per thread. Both reduced
precision versions use 255 registers and 7,328 local bytes. At
width 16 the extra 1.8% time for mixed precision over FP32 buys
a factor of 21 smaller worst likelihood change on this pair.
The Plik covariance distances stay below 0.002 for mixed precision.
The original SimAll values agree on both inputs for every solver.
Two inputs cannot establish a bound on posterior bias.

All trajectories used the same aligned Rodas5P controller with the
original 0.03 ceiling. Source revision
[f989e20](https://github.com/irosphis/ABCMB/commit/f989e20309a22fead257225b44469606b1504ca4)
also includes a separate phase limiter. Its timings should be compared
with the matching control. No sampler selected the independent
kernels. To rescore in the isolated CPU environment, run the following
from research/planck after collecting the independent output.

```bash
python hmc/reference/score_independent.py results/thread \
  --data "$PLANCK_DATA" --out results/thread-t4.json
```
