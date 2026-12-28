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
