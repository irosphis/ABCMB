# Local factorization of the ABCMB scalar hierarchy on a T4

[CUDA factorization](factor.cu) · [Propagation kernel](trajectory_cuda.py) · [Measurements](trajectory-local.json) · [Timing audit](audit_local.py) · [Earlier baseline](TRAJECTORY.md)

**Local factorization reduced the median cost of an early segment from
170.61 ms to 64.54 ms against the shared ABCMB reference.** The new
path was faster in all 12 paired measurements, with a median paired
ratio of 2.64. The timed path regenerates the physical coefficients
every call. Only the fixed early segment has been accelerated. The
[full forward comparison](../forward/CHORD.md) and the
[HMC pilot](../projection/INTERIOR.md) still use their original solvers.

## Same-session comparison

One Tesla T4, 15,360 MiB, driver 580.82.07, JAX 0.8.1, CuPy 13.6.0,
FP64 throughout. After compilation and at least two seconds of sustained
device work, the driver alternates execution order and synchronizes
each call. The first column gives the median of 12 wall times.

| Timed operation | Median, ms | Range, ms |
|---|---:|---:|
| ABCMB shared stage reference | 170.61 | 168.98–174.01 |
| JAX preparation of all 26 rows | 307.38 | 306.41–309.98 |
| JAX replay given those rows | 23.07 | 22.94–23.86 |
| CUDA replay given those rows | 7.29 | 7.27–7.31 |
| JAX preparation and CUDA replay | 315.19 | 314.59–317.21 |
| JAX preparation of 11 physical fields | 42.19 | 42.09–43.02 |
| CUDA local factorization and propagation given those fields | 21.02 | 20.99–21.44 |
| **Regenerate fields, factor and propagate** | **64.54** | **64.26–65.95** |

The last row includes JAX assembly, host checks of invalid flags,
DLPack buffer sharing, the CUDA launch and synchronization. It is timed
directly. The paired native-to-local ratios range from 2.57 to 2.70.
The median paired ratio against the earlier GPU design in this session
is 4.89. Building the full factors took 211.49 ms in the earlier
session and 307.38 ms here. We have no attribution for that variation.
The compared native and precomputed outputs at the final step were
bitwise equal to their respective archives from that session.

Local factorization adds about 14 ms to a propagation kernel given
precomputed factors, while eliminating the need to build a global
inverse representation. Generating the remaining fields alone costs
about 65% of the new total. A full solver needs those fields on demand
at trial times that depend on the state of each wave mode.

The native first call took 132.05 s. The 26-row builder and JAX
replay took 25.74 s and 6.46 s on first use. The 11-field builder took
25.53 s. The two CUDA first calls took 2.17 s for replay and 2.40 s
for the local kernel. These calls include compilation in a shared
process and exclude model setup and background calculation.

The input array falls from 588.43 MiB to 248.95 MiB, a 57.7% reduction.
Each CUDA block uses 29,744 bytes of shared memory, up from 1,152 bytes.
Both compiled kernels report 72 registers per thread and zero local
bytes. The benchmark holds both layouts for comparison. Its JAX
allocator peaked at 2,126 MiB and one-second device samples reached
4,489 MiB. These totals cannot quantify a standalone peak saving.

## Where the work moved

The stage operator in this interval is $A=D+UV$. At a given time
$D$ is tridiagonal and $U,V$ couple 103 scalar rows through four
source quantities. See the [physical derivation](FEEDBACK.md).
Let $s=\gamma\Delta\ln a$. For each distinct implicit node, the
CUDA block computes

$$
B=I-sD,\qquad W=B^{-1}sU,\qquad K=I_4-VW.
$$

For any stage right-hand side $b$, the solution is

$$
z=B^{-1}b,\qquad x=z+(WK^{-1})(Vz).
$$

One block owns one cosmology and wave number. Its 128 threads process
103 rows, with the remaining lanes present at every barrier. Parallel
cyclic reduction eliminates neighbors at distances 1, 2, 4, 8 and
16 and carries four response columns through the same operations.
Warp shuffles and a reduction across four warps form the 16 entries
of $VW$. Eight lanes eliminate the augmented matrix $[K\mid I_4]$
using partial row pivoting. The block stores elimination weights, the
reciprocal diagonal and $WK^{-1}$ in shared memory. It applies them
to the first stage solution and the correction from its residual.
The last two implicit stages share one node, so each step factors
five systems. The explicit first stage only reads the physical fields.

The [original experiment](TRAJECTORY.md) stored 26 FP64 values per
row and node, including a uniform factor slot at the explicit stage.
The [new driver](trajectory.py) passes only three diagonals, four
response columns and four source rows. It still computes these 11
fields in JAX at each physical time. No operator is reused between
cosmologies or batches.

The kernel flags nonpositive or nonfinite local pivots, a residual
off-diagonal after five reductions, invalid boundary couplings,
zero or nonfinite core pivots and nonfinite corrected responses.
The driver also rejects nonfinite inputs, nonzero frozen-moment
couplings and approximation switches inside this interval. These
checks cannot detect every ill-conditioned nonsingular system.

## Accuracy and scope

Every path starts at ABCMB's own mode-dependent initial time and
advances 12 prescribed intervals of $\Delta\ln a=0.01$. The two
cosmologies have 200 wave numbers each, giving 4,800 step comparisons
and 24,000 distinct implicit factorizations. Both CUDA paths implement
the same Kvaerno5 stage updates and use the factored operator for
the residual. The [native reference](../shared/README.md) uses
ABCMB's original species equations and shared stage solver. All
paths return the state, embedded estimate and seven scaled slopes
for each step. The error metrics use all these outputs.

| Local vs shared ABCMB | Maximum absolute | Largest vector-relative | Relative L2 |
|---|---:|---:|---:|
| State | 1.29e-16 | 1.29e-16 | 2.25e-17 |
| Seven stage increments | 7.74e-11 | 9.73e-7 | 1.41e-8 |
| Embedded error estimate | 1.58e-11 | 0.0836 | 4.66e-5 |

The vector-relative metric divides the maximum absolute error by the
largest absolute reference component within each vector. Excluding
the metric variable, the largest relative state difference at the
final step is 3.20e-14. Moving factorization from JAX to CUDA changed
the precomputed CUDA state by at most 1.09e-19 across all steps.
Regenerating the inputs and splitting the local launch by time step
both reproduced the corresponding single-launch outputs exactly.

The error estimate is a small cancellation residual. Its maximum
relative difference of 8.36% deserves a controller test even with
the state agreement above. At the last step the largest RMS estimate
divided by the smallest absolute tolerance (1e-10) was below 4.45e-5
for both solvers. This upper bound only covers the saved final step.
It says nothing about the agreement of adaptive schedules near a
rejection threshold.

The benchmark does not cover step rejection, dense output at the
requested times, late-time switches, projection, the CMB likelihood,
or derivatives through CuPy. Its native control uses the shared stage
method developed for sensitivities. The fastest full forward path
instead reuses a single chord preconditioner. Applying this speed
ratio to the full spectra or to a sampling round would be invalid.

## Reproduction

Use [commit 6441e12](https://github.com/irosphis/ABCMB/commit/6441e124dc9c21800380e2a57b636a9f9f09f1f0)
or the current research branch and the [Planck environment](../README.md).
Use the CUDA 12 runtime and NVRTC libraries on the library path. The
[CUDA test](../../../../pytests/test_trajectory.py) compares against
independent dense FP64 solves, forces a pivot exchange and checks three
failures. The CPU tests verify the JAX reference. From the repository
root, run

```sh
python -m pip install cupy-cuda12x==13.6.0
export JAX_ENABLE_X64=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda,cpu
python -m pytest -q pytests/test_trajectory.py -k local_cuda -rs
cd research/planck
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
python hmc/operator/trajectory.py gpu --local --steps 12 --width 200
python hmc/operator/audit_local.py gpu
```

The audit script is included with this report. It reads the timing
samples in `summary.json` and the archived final step in `last.npz`.
When running on CPU, omit `--local` and select `JAX_PLATFORMS=cpu`
for the JAX reference only.
