# Reusing implicit stage factorizations on a Tesla T4

[Timings and differences](measurements.json) · [Endpoint replay](replay.json) · [Solver](../../../../abcmb/utils/fixediter_kvaerno5.py)

Reusing the five distinct implicit matrices reduced the time per pair of
gradients by **15.1%** and reduced the perturbation time by **23.2%**.
The experiment used the same Tesla T4 for both runs. Each process used
the CPU for the background and its four active tangents, then the GPU
for the remaining stages. Times include synchronization and transfers.
Each pair has two cosmologies with six spectral derivatives per cosmology
and 21 nuisance parameters each. Each row for a warm stage is the mean
of four paired evaluations without recompilation.

| Quantity | cyclic | shared |
|---|---:|---:|
| Background and transfer to GPU (s) | 3.786 | 4.062 |
| Perturbations (s) | 22.155 | 17.024 |
| Spectra and lensing (s) | 6.319 | 6.292 |
| Planck score and pullback (s) | 0.013 | 0.013 |
| Complete gradient pair (s) | 32.273 | 27.391 |
| Range for four pairs (s) | 31.51–33.17 | 26.86–27.94 |
| Single HMC round, two chains, two steps (s) | 68.01 | 55.36 |
| Setup through metric construction (s) | 684.1 | 523.5 |
| Recorded XLA compilation events (s) | 452.4 | 303.1 |
| Peak JAX allocator (MiB) | 2598 | 2598 |
| Highest sampled device usage (MiB) | 6415 | 5389 |

On a [different T4 session](../moments/README.md), cyclic with GPU
background took 4.98 s for that stage and 31.99 s for the whole pair.
Moving the background alone to CPU showed no net gradient throughput
gain across those sessions. Its benefit in the [primal benchmark](../forward/README.md)
does not predict its value when differentiated.

## Numerical impact

The likelihood is full Planck 2018 Plik TTTEEE, Commander TT and
original SimAll EE, without lensing reconstruction. The 200-mode
sparse perturbation grid and 2,496 transfer wave numbers are fixed.
Across the [ten identical physical points](../stage/points.json) the
largest absolute log likelihood difference was 0.002751. Almost all
of it came from Plik. SimAll gave identical values. The largest
relative L2 differences were 0.0000741 for a spectral derivative and
0.00165 for the scaled cosmological force.

Both runs used BlackJAX 1.3 with a frozen metric per run, a step size
of 0.65 and seed 20261213. The two acceptance probabilities were
(0.7146, 0.8338) and (0.7125, 0.8350). Each run rejected the first
proposal and accepted the second. CPU replay of the stored spectra,
forces and integration steps reproduced the probabilities within
4.7e-12. In each run omitting SimAll at the endpoints would have
flipped one decision. Replay checks the HMC arithmetic with the saved
theory outputs. It supplies no independent Boltzmann validation.
Two proposals per run cannot determine ESS, posterior shifts or
long-run acceptance. The optional mode stays experimental.

## Which work is shared?

ABCMB evolves a linear scalar hierarchy. At fixed time and mode its
right-hand side has the form $F_i(y)=A_i y$. Kvaerno5 has six implicit
stages at five distinct times. Define

$$
q_i = y_n + h\sum_{j<i} a_{ij} f_j,\qquad M_i=I-\gamma h A_i .
$$

The control uses six chord iterations per implicit stage with the
first stage's frozen preconditioner. The [implicit forward derivative](../IMPLICIT.md)
also needs the four other factorizations. The experimental path builds
all five together, reuses each one for the stage and its derivatives,
and shares the last one between the last two stages. For each primal stage
it computes

$$
u_i = M_i^{-1} F_i(q_i),\qquad
e_i = M_i^{-1}[u_i-F_i(q_i+\gamma h u_i)],\qquad
f_i=u_i-e_i .
$$

The physical right-hand side supplies the residual. The adaptive error
estimate includes $|\gamma h e_i|$. This saves repeated right-hand side
calls, but it can change the accepted steps and dense output. The first
stage also moves to cyclic reduction in the experimental implementation.
The comparison measures this package of changes. It cannot isolate a
single kernel. The path requires the supported linear scalar hierarchy.

The [CPU step counts](steps.json) cover two seeds and 200 modes per seed.
The total rose from 220,316 to 220,379 attempted steps. Of 400 trajectories,
341 changed step count. The largest absolute difference was 85. Small
aggregate changes therefore cannot certify accuracy.

## Reproduction

Use the [Planck setup](../README.md), the [GPU source tree](https://github.com/irosphis/ABCMB/commit/d1ba501e1ec00d8647b6a93b05277ff8f93fb7da)
and a new output directory. Run from `research/planck`. Use UTC for the
GPU telemetry. The two Python processes shared one compilation cache.
First calls include execution and compilation and can see different
cache contents. All four warm pairs per variant used the same eight
fixed positions, preceded by the two seeds. The two HMC proposals
per variant are additional positions.

```sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset CLIPY_NOJAX
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false python hmc/moments/steps.py steps.json --implicit-mode shared
mkdir shared-results
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 > shared-results/gpu_samples.csv &
monitor=$!
bash hmc/shared/benchmark.sh shared-results
kill "$monitor"
python hmc/shared/compare.py shared-results --output measurements.json
for name in cyclic shared
do
  JAX_PLATFORMS=cpu python hmc/replay.py --data data --out "shared-results/$name" --report "$name.json"
done
```
