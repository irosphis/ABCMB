# Fusing the early ABCMB trajectory on a Tesla T4

[Follow-up with local factorization](LOCAL.md) · [Interleaved GPU measurements](trajectory-balanced.json) · [Initial GPU measurements](trajectory-t4.json) · [CPU comparison](trajectory-cpu.json) · [CUDA kernel](trajectory_cuda.py) · [JAX driver](trajectory.py)

**The fused CUDA kernel took 7.56 ms to advance 400 modes over 12 steps.
Generating the operators and then advancing the same modes took 220.88 ms.**
The native fixed-step ABCMB control took 172.79 ms. Preparing the coefficients
outside the kernel loses the speed advantage. This prototype stays separate
from the Planck and HMC paths.

## Same-session experiment

All times below are synchronized wall times on one Tesla T4 with 15,360 MiB,
driver 580.82.07, JAX 0.8.1, CuPy 13.6.0 and double precision.
We interleaved 12 measurements per method after compilation and a sustained
warmup. Each time refers to two cosmologies and all 200 modes per cosmology.
The native measurement includes the physical RHS and implicit solves.
The two CUDA variants read the same precomputed device array.

| Measured work | Median (ms) | Range (ms) |
|---|---:|---:|
| Native shared ABCMB steps | 172.79 | 172.21–174.06 |
| Build physical operators and inverse factors | 211.49 | 209.14–213.37 |
| Diagnostic build of fields alone | 42.29 | 42.17–42.77 |
| JAX scan on precomputed data | 23.09 | 22.94–24.02 |
| CUDA on precomputed data, 12 launches | 7.71 | 7.42–8.03 |
| CUDA on precomputed data, one launch | 7.56 | 7.24–7.75 |
| Regenerate factors and run one CUDA launch | 220.88 | 217.10–223.37 |

The median paired speed ratio from JAX replay to one CUDA launch
was 3.05. The ratio from twelve CUDA launches to one was only 1.025.
The single launch was faster in ten of twelve pairs. Most of the
replay benefit was already present in the one-launch-per-step
version. That version keeps the six implicit stages, their residual
corrections, neighbor eliminations, and four source reductions inside
the block. These data do not identify the contribution of every
individual operation.

The combined method was slower than native in all twelve pairs.
Its median paired time ratio was 1.277. A separate measurement of
preparation alone took roughly 96% of the combined time. At the
observed propagation cost the preparation budget to break even with
native is at most 165 ms. Even eliminating the CUDA launch entirely
would still leave the measured preparation above this budget.
The fields-only measurement makes factorization and the extra
coefficient storage the first targets for device-side work.

First calls including compilation took 124.45 s for native evolution,
26.17 s for full coefficient preparation, 22.45 s for the fields
diagnostic, 7.34 s for JAX replay and 1.90 s for CUDA replay.
The JAX allocator peaked at 2,126.1 MiB. The highest one-second device
sample was 4,455 MiB. These scopes differ because CuPy and other
allocations are outside JAX's allocator.

## Accuracy

The comparison covers the original states, the controller estimate and
all seven stage increments at every step. We divide each vector's
infinity-norm difference by the corresponding reference norm. The
second error metric is a global L2 ratio across steps and modes.

| One CUDA launch vs native | Maximum absolute difference | Largest relative difference | Relative L2 |
|---|---:|---:|---:|
| State | 1.29e-16 | 1.29e-16 | 2.25e-17 |
| Scaled stage increments | 7.74e-11 | 9.73e-7 | 1.41e-8 |
| Embedded error estimate | 1.58e-11 | 0.0836 | 4.67e-5 |

The initial metric component can dominate the state norm. Excluding
that component, the maximum relative difference across modes at the
last step was 3.20e-14. The estimate is a small residual and shows
larger relative differences. Neither accepting the proposed steps nor
preserving an adaptive schedule has been established. The two GPU
runs returned bitwise identical archived final states, estimates and
increments for each respective implementation.

The [CPU comparison](trajectory-cpu.json) used eight representative
wave numbers from each cosmology. The [unit test](../../../../pytests/test_trajectory.py)
checks a two-step JAX replay and its incoming-state JVP against
independent dense solves. The CuPy experiment has no custom
cosmological derivative and is excluded from HMC.

## Physical inputs and limits

The [driver](trajectory.py) obtains the actual initial conditions,
per-mode starting times, background, and metric sources from the
ABCMB fork. It uses two seed cosmologies, 200 wave numbers each and
all 103 scalar components. The starting values of $\ln a$ range
from -17.174 to -10. Each mode advances twelve steps of length 0.01,
the initial proposed step of the adaptive solver. The interval
precedes the massless and massive neutrino fluid switches and
radiation streaming. The builder rejects a switch or a nonzero
frozen-moment source in this window.

The native comparison runs the fork's [shared Kvaerno5
step](../shared/README.md) with the physical RHS, FP64 and the
same prescribed steps. This controls the schedule, avoiding
trajectory differences caused by the step controller. Every version
returns all 12 states, embedded error estimates and seven scaled
stage slopes. All three start from the same background and initial
conditions. None includes background setup, rejected steps, dense
interpolation, projection, Planck likelihoods or HMC. These short
measurements cannot be extrapolated to a full CMB solve.

## What is fused

At a prescribed time, the [four-source decomposition](FEEDBACK.md)
gives $A=D+UV$ before the first approximation switch. Each distinct
implicit stage needs

$$
q_i=y_n+\Delta t\sum_{j<i}a_{ij} f_j,\quad
M_i=I-\gamma\Delta t A_i,\quad
u_i=M_i^{-1} A_iq_i,
$$

$$
f_i=u_i-M_i^{-1}\left[u_i-A_i(q_i+\gamma\Delta t\,u_i)\right].
$$

The direct reference computes the residual with ABCMB species
functions. The two replay paths use the factored physical operator.
They share a JAX array of coefficients and inverse factors per node.
The layout contains the three local diagonals, four response vectors,
four source maps, five pairs of elimination vectors, a reciprocal
diagonal and four Woodbury response columns. Six nodes per step
include a uniform slot for the explicit initial stage and five
distinct implicit nodes. The two final implicit stages use the
same node.

The [experimental CUDA kernel](trajectory_cuda.py) assigns 128 threads
to a mode. Each active thread owns one of the 103 rows. All threads
participate in the shared memory barriers and reductions. Warp shuffles
and a four-warp block reduction evaluate the four source maps. The
kernel keeps the stage slopes local and uses shared memory to exchange
neighbor values. It consumes FP64 buffers from JAX using DLPack and
writes to a separate CuPy allocation. The same compiled kernel can run
one step at a time, reading the last output back from device memory,
or run the whole interval in one launch. The two modes give identical
outputs in the harness. There is no host transfer of the integration
state in either case.

The coefficient array alone occupies 588.43 MiB for 12 steps.
At 500 steps a uniform allocation of that shape would require
23.94 GiB. A full solver would also need different times at each
adaptive trial. Reusing these precomputed arrays across cosmologies
would change the physics. This rules out this layout for the full T4
trajectory. It remains useful for separating preparation from evolution.

## Timing control

In the [first T4 run](trajectory-t4.json), the first six fused CUDA
samples clustered near 19.7 ms and the last six near 8.0 ms. A split
sample landed between the two groups. Dividing the two unpaired
medians would suggest a 20% gain. The median ratio of adjacent split
and fused samples was only 1.014. We cannot identify the cause of this
timing transition from that run. The repeat heats the device with
alternating launches for at least two seconds after compilation,
then interleaves the two CUDA calls with the native and precomputed
JAX methods. It also times building all operators, checking the
switch flags, sharing the buffer through DLPack, and performing the
CUDA evolution in a single timed call. That last measurement is the
relevant comparison against the native fixed-step reference.

The fields-only diagnostic constructs and checks the three diagonals
and two low-rank maps. The full preparation additionally eliminates
the local blocks and builds the 4 by 4 corrections. These are
separately compiled programs with different output sizes. Their time
difference includes data movement and compiler decisions.

## Reproduction

Use the [Planck environment](../README.md) with the CUDA 12 ABCMB
dependencies and an isolated T4. The first run used
[ac1838d](https://github.com/irosphis/ABCMB/commit/ac1838d12c042547a957cbc9dd6cb733cdda588f).
The interleaved experiment used
[6cd1f22](https://github.com/irosphis/ABCMB/commit/6cd1f229007b4f5f2b22076a1df11cebafcb2d83).
The CUDA dependency is optional and only imported for GPU replay.
Run from the repository root with the CUDA 12 runtime libraries and
NVRTC on the library path.

```sh
python -m pip install cupy-cuda12x==13.6.0
python -m pytest -q pytests/test_trajectory.py pytests/test_feedback.py
cd research/planck
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
JAX_PLATFORMS=cuda,cpu python hmc/operator/trajectory.py gpu --steps 12 --width 200
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false python hmc/operator/trajectory.py cpu --steps 12 --width 8
```

Inspect `summary.json` and `last.npz` in each output directory.
In the interleaved GPU report use `cuda.warm_s` for the paired
samples. The earlier stage-specific warmup calls are preserved
outside this object so that the two timings can be distinguished.

## Next implementation decision

Retain the original equations and generate the local diagonals and
gravity, drag and polarization maps from the physical coefficients
at each trial time. A fused solver should reduce these systems in
registers or shared memory and reuse the local factors immediately.
It must also handle rejected steps, save the dense interpolation
slopes, and honor approximation switches at each internal stage.
Only a version with those properties, a checked implicit derivative
and a full Planck comparison can replace the current solver. This
experiment removes the case for spending effort on time-loop fusion
alone.
