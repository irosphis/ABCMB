# Four global sources in the scalar perturbation equations

[Assembly and solve](feedback.py) · [Matrix checks](feedback-matrices.json) · [Stage benchmark](feedback_bench.py) · [Fused CUDA trajectory](TRAJECTORY.md)

For the 103-variable scalar LCDM configuration in this fork, each
implicit linear system admits a tridiagonal part, a correction from
frozen moments, and **four global source terms**. This changes the
dense solve from the 25-dimensional Schur complement of the current
solver to a four-dimensional system. All 103 physical unknowns are
retained. This is an isolated stage implementation. The adaptive
trajectory and the HMC results in this repository still use the earlier
solver.

## Source separation

At fixed time, wave number and cosmology, the state derivative is
linear in the perturbations. Use the conventions of
[ABCMB's species](../../../../abcmb/species.py) and
[metric equations](../../../../abcmb/perturbations.py). With primes
denoting derivatives with respect to $\ln a$, the four scalars are

$$
Vy = (h',\,\eta',\,\theta_\gamma^{\rm eff}-\theta_b,\,
        2\sigma_\gamma+G_0+G_2)^T.
$$

Here $h'$ denotes the synchronous metric perturbation derivative.
The photon velocity uses ABCMB's analytic substitution when radiation
streaming is active. The third scalar supplies the drag in the photon
and baryon Euler equations. The last scalar supplies the Thomson
polarization source, with coefficients $(1/20,1/2,1/10)/(aH\tau_c)$
in the photon shear and polarization equations. The shear damping
left after taking out this source is $-\sigma_\gamma/(aH\tau_c)$.
Both photon and massless neutrino rows follow the original masks.

Setting these four sources to zero leaves neighboring multipole
couplings and a special contribution from the massive neutrino sector.
When the massive neutrino fluid approximation starts, the three bins
freeze. Their nine lowest moments still drive the three fluid correction
rows. Write $C$ for this $3\times9$ map embedded into the full state.
It vanishes whenever the bins evolve. Let $D$ denote the remaining
tridiagonal operator. The full matrix has the form

$$
A = D+C+UV, \qquad
B = I-s(D+C), \qquad s=\gamma\Delta\ln a.
$$

Three colored probes obtain $D$ from the original species equations,
four source injections give $U$, and reverse differentiation of the
four scalar functions gives $V$. A separate reverse differentiation
of the three correction equations gives $C$. This assembly avoids a
dense $103\times103$ Jacobian. It still calls the ABCMB source, metric
and background functions.

## Linear solve

For any column $b$, solve $Bz=b$ by adding $s Cb$ to $b$ before
solving the tridiagonal part. This works because the columns that
feed a nonzero $C$ correspond to identity rows of $B$. It also holds
for arbitrary incoming sensitivity columns. With $W=B^{-1}sU$,

$$
(I-sA)x=b,\qquad
(I_4-VW)q=Vz,\qquad x=z+Wq .
$$

This is the Woodbury identity. The tridiagonal reference uses JAX's
standard direct solve. The parallel version eliminates neighbors at
distances 1, 2, 4, 8 and 16. The longest individual scalar chain has
18 entries. The implementation returns nonfinite values on an unsafe
pivot or a remaining coupling. Both test harnesses check finiteness.
These formulas depend on this species layout and these switch rules.
A different hierarchy requires a new derivation and a fresh audit.

## Accuracy

The independent comparison evaluates the original dense Jacobian with
forward AD at 11 fixed times, two Planck inputs and 200 modes each.
These 4,400 matrices cover all four switch configurations, including
diagnostic points beyond individual trajectories. Every matrix uses
one physical slope on a random state and three arbitrary RHS columns
at each scale. The CPU reference is an FP64 dense NumPy solve. Errors
below are maxima across matrices and columns. The solution metric
divides the infinity norm of the error by that of the reference.
The normwise backward error is $\|Mx-b\|_\infty/
(\|M\|_\infty\|x\|_\infty+\|b\|_\infty)$ for $M=I-sA$.

| Step | Maximum solution error | Maximum backward error |
|---:|---:|---:|
| 0.0001 | 8.07e-14 | 3.62e-15 |
| 0.001 | 3.51e-13 | 3.43e-14 |
| 0.01 | 3.02e-11 | 3.37e-13 |

The maximum entrywise reconstruction discrepancy,
$|\Delta A_{ij}|/(1+|A_{ij}|)$, was 9.06e-13 or less.
Without an optimization barrier on constant probe directions we
reproduced the JAX 0.8.1 issue documented in
[compressed_jacobian](../../../../abcmb/utils/fixediter_kvaerno5.py).
Rows 8 through 15 of the photon temperature hierarchy disagreed with
the dense Jacobian. At step 0.001 the largest solution difference
was 0.0810 before the barrier. All derivative unit tests use generated
coefficients. They check the linear algebra and its JVP, independently
of the physical audit.

## Assembly and solution on a Tesla T4

[GPU samples](feedback-t4.json) · [CPU samples](feedback-cpu.json)

**The current four-source implementation lost to the existing shared
solver on GPU.** It won the isolated CPU comparison. The fastest
GPU version in this experiment retained the original 25-variable
Schur complement and cyclic tail inverses.

Each batch assembles 2,000 physical stage matrices from two cosmologies,
200 modes and five fixed times. Each matrix is applied as an inverse
to five Gaussian columns. This workload isolates stage algebra and
does not time a Kvaerno5 trajectory, a parameter gradient or a
likelihood. The five time slices use the same vectors. The timed
functions consume dynamic inputs and return their solutions to
the device. We synchronized every call, alternated the execution
order and report the median of twelve warm calls. The dense reference
forms and solves the full 103-variable system. The shared and colored
methods use ABCMB's existing high-multipole Schur layout. The four-source
GPU method uses parallel tridiagonal elimination and a $4\times4$ solve.

| Method | T4 median (ms) | T4 range (ms) | T4 first call (s) | Max relative error on T4 | CPU median (ms) |
|---|---:|---:|---:|---:|---:|
| Dense | 74.125 | 73.93–107.44 | 11.66 | Reference | 661.7 |
| Shared | 12.767 | 12.51–18.36 | 21.29 | 2.83e-14 | 591.1 |
| Colored | 17.348 | 17.15–41.12 | 17.20 | 2.83e-14 | 281.1 |
| Four sources | 21.805 | 21.51–53.72 | 27.12 | 7.07e-12 | 171.9 |

The T4 peak JAX allocator usage for this experiment was 405.4 MiB.
The CPU was an AMD EPYC 9V74 under a four-CPU quota. Other local
research jobs were active during its matrix benchmark. The CPU
numbers should only be used to interpret the qualitative change in
ordering. The GPU comparison was in the [same T4 session](../forward/CHORD.md)
as the forward benchmark, in a separate ABCMB process.

The four-source method needs reverse differentiation for the metric
and fluid maps, sparse updates, five neighbor-elimination sweeps and a
small dense solve. It also carries all 103 rows during each sweep.
Shrinking the dense core alone did not reduce the total device time.
No trace here attributes the slowdown to one of those operations.
A future implementation should time assembly and substitution
separately, then test a fused per-trajectory implementation before
enabling a solver option in ABCMB.

## A complete step with four physical derivatives

[Step implementation](feedback_step.py) · [Per-stage AD](feedback-step.json) · [Grouped AD](feedback-grouped.json)

The preceding benchmark measures linear systems. A full forward-mode
Kvaerno5 step also constructs stage states, evaluates physical sources,
corrects residuals, computes a controller estimate, and saves all seven
slopes needed for dense output. We checked two implementations using
the same ABCMB backgrounds, two cosmologies, 200 wave numbers, and
derivatives with respect to baryon density, cold dark matter density,
$h$ and optical depth. The primordial amplitude and tilt do not enter
this stage. Initial states were fixed Gaussian test vectors. The four
step starts were $\ln a=-9,-7,-6,-0.1$, with step length 0.001.
These calls evaluate physical coefficients at chosen times and
include modes away from their usual trajectory intervals.

Both methods store the five distinct sets of elimination coefficients.
They reuse $W (I_4 - VW)^{-1}$ across primal and derivative columns.
The first method invokes JAX's implicit differentiation separately for
each stage through `custom_linear_solve`. The second uses the compressed
operator at the predicted stage state and the original physical RHS for
the residual. It evaluates all partial derivatives at fixed slopes in
one batched call. It then substitutes the forward tangents in order.
This comparison therefore changes both the derivative scheduling and
how the primal RHS is evaluated.

| CPU call for two cosmologies | Shared control | Four sources | Ratio of times |
|---|---:|---:|---:|
| Per-stage implicit differentiation | 0.748 s | 0.818 s | 0.91 |
| Grouped sources and operator reuse | 0.609 s | 0.452 s | 1.35 |
| [Grouped repeat](feedback-repeat.json) after factoring out common code | 0.720 s | 0.430 s | 1.67 |

Each entry is the median of 16 synchronized calls, four repeats per
time after an initial call. Each row has its own shared control.
The repeat reproduced every reported numerical difference exactly.
The variation of the control illustrates why absolute times across
jobs should be interpreted cautiously. The first grouped call took
50.62 s including compilation, against 41.03 s for the matching
shared solver. These CPU results are separate from the GPU matrix
experiment.

For the grouped solver the largest per-vector relative differences
in the state, its JVP, the stage increments and their JVPs were
$1.09\times10^{-15}$, $1.25\times10^{-14}$, $7.47\times10^{-15}$
and $7.42\times10^{-14}$. The controller's embedded error estimate
had relative L2 differences up to $3.42\times10^{-7}$ and maximum
absolute difference $3.67\times10^{-8}$. Its largest per-vector
relative difference was 2.98 and its JVP reached 4.76. Relative
metrics on small cancellation residuals can be large. This leaves
step acceptance and the resulting time grid unverified. The next
integration should measure trajectories and saved spectra with the
same adaptive tolerances before enabling this path in HMC.

## Reproduction

Use the [Planck environment](../README.md). The GPU matrix benchmark
used [339d99a](https://github.com/irosphis/ABCMB/commit/339d99a2e88cf82aa3b1b0c5b935d8db8ca0b819).
The current branch also includes the full-step probes. From the
repository root run

```sh
python -m pytest -q pytests/test_feedback.py
cd research/planck
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
JAX_PLATFORMS=cuda,cpu python hmc/operator/feedback_bench.py gpu-probe
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/operator/check_feedback.py feedback-matrices.json
python hmc/operator/feedback_bench.py cpu-probe
python hmc/operator/verify_step.py step.json
python hmc/operator/verify_step.py step-grouped.json --grouped
```
