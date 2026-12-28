# Native endpoints and a cached interior force

[Implementation](../run_forces.py) · [Integrator](../dynamics.py) · [Analytic test](interior.json)

The optional `--interior-table float32` or `--interior-table float64` setting
builds one radial table at the first fixed seed before sampling. The setting
controls the table and matrix multiplication precision. Physical source
evolution, lensing and HMC remain in FP64. All trajectory endpoints use
the native ABCMB projection and full Planck likelihood, including SimAll.
The interior potential value is diagnostic only.

Let $D$ be a drift of length $h$ and $K(F,h)$ a momentum kick by $h F(q)$.
With a frozen metric, a native endpoint force $F$ and a cached interior
force $G$, the sequence for $L$ steps in execution order is

$$
K(F,h/2)\;D\;[K(G,h)\;D]^{L-1}\;K(F,h/2).
$$

Successive half kicks at the same interior position combine into one kick.
A kick adds a position-dependent vector to momentum, so its Jacobian is
triangular with unit diagonal. A drift has the same property after
exchanging momentum and position. Momentum reversal inverts each of
these maps. The sequence is symmetric, so following it with a momentum
flip gives an involution with unit absolute determinant. This justifies
Metropolis correction using the native Hamiltonian at the endpoints,
even if the interior force is approximate. This argument requires a
deterministic force, a fixed reference independent of the current Markov
state and a consistent endpoint force after both acceptance and rejection.

The [CPU test](../check_hmc.py) uses a two-dimensional unit Gaussian
with a weight of four on the positive half-plane. The interior density
is deliberately set to $500|q|^2$ and the interior force to $-0.91q$.
The endpoint force is also imperfect. Across eight chains of 10,240
retained states each, the positive fraction was 0.80055 (exact 0.8).
The reversal error at the test point was 2.22e-16 and the absolute
Jacobian determinant was 0.9999999999999998. This test exercises the
BlackJAX transition on an analytic target. It cannot establish the
acceptance rate for Planck.

## Commands

From `research/planck`, use the [Planck environment](../README.md).
The first command writes the analytic check in a fresh directory.
The GPU command alternates two variants with identical initial conditions,
metric and random draws. The `native` label uses native forces everywhere.
The `hmc` label uses cached forces only inside the trajectory. Saved
states, intermediate spectra, endpoint probabilities and synchronized stage
timings are separate.

```sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
mkdir check
(cd check && JAX_PLATFORMS=cpu python ../hmc/check_hmc.py)
JAX_PLATFORMS=cuda,cpu python hmc/run_forces.py --data data --out paired \
    --grid sparse --implicit-mode shared --indexed-saves --row-major \
    --host-background --compact-history --steps 2 --rounds 2 \
    --interior-table float32 --paired-interior
JAX_PLATFORMS=cpu python hmc/replay.py --data data --out paired --report paired-replay.json
```
