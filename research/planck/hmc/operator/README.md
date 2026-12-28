# Active equations in the ABCMB scalar hierarchy

[Step census](regimes.json) · [Matrix audit](rows.json) · [JAX reduction](active.py)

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
