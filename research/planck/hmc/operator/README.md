# Active equations in the ABCMB scalar hierarchy

[Four-source matrix and step tests](FEEDBACK.md) · [Step census](regimes.json) · [Matrix audit](rows.json) · [JAX reduction](active.py) · [Fused CUDA trajectory](TRAJECTORY.md)

On the two Planck seeds, **44.69% of accepted implicit stages** had
at most 34 active equations. The current JAX solver still carries
arrays for 103 evolved variables. ABCMB already uses a Schur
complement and tridiagonal hierarchy blocks. A reduction in row count
does not translate directly to runtime or a cubic dense speedup.

## Where rows disappear

The massless neutrino fluid approximation (UFA) switches at
$k\tau>30$. The massive neutrino fluid approximation (3EFA) switches
at $k\tau>31$. The radiation streaming approximation (RSA) requires
both $k\tau>240$ and the opacity condition in ABCMB's separate
switch lookup. Applying a common matrix scaling across wave numbers
can cross these boundaries. Within one stage, the active rows follow
from [the species equations](../../../../abcmb/species.py) and
[the RSA mask](../../../../abcmb/perturbations.py).

| Flags | Active rows | Stages | Fraction |
|---|---:|---:|---:|
| None | 100 | 623,172 | 52.39% |
| UFA | 85 | 34,752 | 2.92% |
| UFA and 3EFA | 34 | 340,845 | 28.66% |
| UFA, 3EFA and RSA | 7 | 190,671 | 16.03% |

This CPU diagnostic uses the [shared stage solver](../shared/README.md)
on the two seeds and 200 perturbation modes each. The observer replaces
the saved dense histories with accepted step times. All 400 step and
rejection counts match the control. Of 220,379 attempts, 198,240
were accepted. The table estimates their 1,189,440 implicit stages
using the Kvaerno5 abscissae. It excludes rejected steps. Adjacent
accepted times can miss a one-ULP offset at an RSA jump. The mean
active width is 65.74. At 202 steps the reconstructed stage flags
changed within a step. One internal stage extends to 1.2303 times the
step length. A single initial mask per step would be unsafe.

## A smaller solve with the original coupling

For slopes frozen by a switch the corresponding Jacobian rows are
zero. In active and frozen coordinates ordered as $a,f$,

$$
M=I-\gamma h A=\begin{pmatrix}M_{aa}&M_{af}\\0&I\end{pmatrix},
\quad x_f=b_f,\qquad M_{aa}x_a=b_a-M_{af}b_f .
$$

The matrix still has columns for frozen variables. Their values
can affect active equations, especially with incoming stage terms
or tangent right-hand sides. Simply dropping those columns gave
relative errors up to 30.84 in the diagnostic.

The audit assembled 4,400 Jacobians across 11 fixed log scale factors,
two cosmologies and 200 modes. It checks the equations at those times,
including points outside some trajectories' integration intervals.
It used the original switches, a fixed diagnostic step of 0.001,
one slope evaluated at a random state and three arbitrary vectors per
matrix. Every omitted row was exactly zero in the Jacobian. NumPy
full and reduced solutions agreed to a maximum relative infinity-norm
difference of 1.18e-13 per RHS. The largest normwise backward error
was 3.14e-16. The JAX cross-check used one physical matrix per flag
combination. Separate tests check full and reduced JVPs on generated
matrices for all four widths.

This is a diagnostic implementation. A GPU kernel must exploit the
structure without densifying the early 100-row systems, evaluating
every branch for every mode or moving trajectories to the host.
The current batched solver still uses its original stage paths.
No timing or posterior gain is claimed for the reduction.

## Reproduction

Use the [Planck environment](../README.md) from the repository root.

```sh
python -m pytest -q pytests/test_active_stages.py
cd research/planck
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true XLA_FLAGS=--xla_cpu_enable_fast_math=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python hmc/operator/regimes.py regimes.json
python hmc/operator/check_rows.py rows.json
```

## Assembling the late system directly from ABCMB

[Single linear solve](late.json) · [Complete Kvaerno5 step](step.json) · [Step code](late_step.py)

The full matrix need never exist when a whole stage has a known mask.
Let $P$ select active rows and $E=P^T$ inject them into the full state.
At a given stage the exact active operator is $B=P F(E)$, where the
linear field acts on each column separately. For active increments $u$,

$$
P F(y_0+E u) = P F(y_0) + B u .
$$

After all three late switches, seven unit probes and one evaluation
at the full initial state suffice per distinct implicit time.
The intercept carries the effects of all frozen columns. For a
Kvaerno5 stage the right-hand side is

$$
(I-\gamma h B_i) f_i =
P F_i(y_0) + B_i h\sum_{j<i}a_{ij}f_j .
$$

We reuse the last pair of coincident nodes and return all seven
full-width slope vectors for dense output. The [standalone solver](active.py)
also handles arbitrary incoming right-hand sides, using the frozen
portion of that right-hand side in its eighth probe.

### CPU timing and limitations

We used JAX 0.8.1 in FP64 on an AMD EPYC 9V74 host with a four-CPU
quota. At $\ln a=-0.1$ both Planck backgrounds have all three switches
active for the same 97 selected modes. The selection is frozen for
this measurement. It covers 194 systems. The right-hand sides and input
states were generated once from a standard Gaussian with seed 381.
Four parameter directions differentiate the physical backgrounds and
coefficients at fixed input states. This is a local algebra benchmark.
It does not test trajectories initialized from primordial perturbations.

| Operation | Control | Seven rows | Median warm ratio |
|---|---:|---:|---:|
| Construct and solve one stage matrix | 32.45 ms cyclic | 2.73 ms | 11.9 |
| One Kvaerno5 step with four JVPs | 273.82 ms shared | 66.04 ms | 4.15 |

Each median uses ten synchronized calls after the first call. The full
step ranged from 0.213 to 0.540 s for the shared path and from 0.057
to 0.124 s for the reduced one. The first calls took 42.04 s and
65.56 s respectively. Compilation cost and CPU variability matter.
The single-solve comparison to dense algebra had a maximum relative
difference of 7.93e-16 for the primal and 2.43e-14 for its JVPs.

For the full step the largest relative differences in the final state
and its four JVPs were 8.29e-16 and 5.27e-15.
The reduced solver evaluates the residual using the active matrix
and intercept, and differentiates that formula directly. The shared
control evaluates the physical field again and uses the implicit
tangent rule. The controller errors therefore deserve a separate
check. Their largest absolute difference was 1.62e-8, with a relative
L2 difference of 2.49e-7. The largest per-system relative error in
the estimate reached 0.592 and in its derivative reached 57.0 where
the denominator was small. The impact on accepted step sizes remains
open. We keep this path separate from production sampling.

Only 16.03% of the accepted implicit stages in the census are in this
regime. Even with uniform stage cost and free regrouping, accelerating
only that fraction by 4.15 would imply a factor of about 1.14 for
the stage work. That conditional estimate excludes rejected steps and
gives no GPU prediction. Closing the large gap to DISCO requires
addressing the earlier hierarchy as well.

From `research/planck` with the CPU settings above, run

```sh
python hmc/operator/late.py late.json
python hmc/operator/step_check.py step.json
```
