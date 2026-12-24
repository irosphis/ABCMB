# Two solver changes and two sparse grid designs for Planck HMC

[Source](https://github.com/irosphis/ABCMB/commit/fe967758cdf022687324671033d264838f967b21) · [Measurements](measurements.json) · [Plik response](sensitivity.json) · [CPU replay](replay.json) · [Reproduction](#reproduce-the-run)

**Parallel cyclic reduction saved 6.4% of the time for a two-chain
gradient evaluation on one Tesla T4.** It preserved the lensed spectra
and likelihood components exactly at ten matched inputs. Joint stage
factorization saved only 1.2%, within the observed timing variation.
Reallocating eight nodes improved the Planck likelihood agreement at
fixed cost but made one low-multipole TE derivative less accurate.
The solver changes and the grid changes were tested separately.
The defaults are unchanged.

![Measured warm times and centered Planck likelihood differences at matched coordinates](comparison.png)

## Speed at fixed inputs

Times in seconds. The perturbation column is part of the gradient
column. One HMC round makes two new gradient evaluations for both
chains and tests two proposals. The HMC round uses its own trajectory.
Only the four matched batches enter the mean gradient time.

| Variant | Perturbations | Gradient | Batch range | HMC round |
|---|---:|---:|---:|---:|
| Original sparse | 23.83 | 34.94 | 34.57–35.72 | 73.47 |
| Joint stage factors | 23.27 | 34.51 | 34.02–34.81 | 71.53 |
| Cyclic reduction | **21.44** | **32.70** | **32.19–33.19** | **67.54** |
| Nested grid | 27.13 | 38.10 | 38.00–38.20 | 77.20 |
| Shifted grid | 23.73 | 34.87 | 34.73–35.14 | 70.89 |

Cyclic reduction cut perturbation time by 10.0%. Its slowest matched
batch was faster than the fastest baseline batch. The four measurements
per variant are too few to quantify long-run speed variation. At the
ten physical positions, the largest relative L2 changes of spectral
derivatives were $2.43\times10^{-13}$ or less for joint factorization
and $2.49\times10^{-13}$ or less for cyclic reduction. The largest
relative changes in the scaled six-component forces were below
$5.3\times10^{-14}$. Identical seeds do not guarantee identical
trajectories, since the preconditioner also uses the derivatives.

The original sparse calculation reproduced all ten archived results
bit for bit. CPU replay reproduced all ten decisions across the five
new HMC rounds. The maximum absolute probability difference in the
replay was below $4.2\times10^{-12}$. All five runs rejected the first
proposal and accepted the second. They share a seed and starting
positions. They cannot establish sampling efficiency, convergence
or posterior constraints.

| Variant | First calls (s) | Backend compilation (s) | Peak JAX allocation (MiB) | Peak sampled GPU use (MiB) |
|---|---:|---:|---:|---:|
| Original sparse | 706.72 | 473.17 | 2598 | 6951 |
| Joint stage factors | 584.61 | 357.33 | 2598 | 6949 |
| Cyclic reduction | 620.38 | 393.32 | 2598 | 6951 |
| Nested grid | 706.43 | 471.81 | 2635 | 6951 |
| Shifted grid | 686.90 | 447.80 | 2598 | 6951 |

First calls include model preparation, the initial gradient and metric
construction. Backend events overlap these calls. The matched batches and
HMC gradient stages reported no backend compilation. Allocator peaks
cover the process. Device use comes from one-second samples and can
miss brief peaks. There was no material memory saving.

## Accuracy against the updated dense run

For each input let $d$ be the sum of the three Planck log likelihoods
on a trial grid minus that sum on the archived 601-mode grid. A constant
offset cancels from a posterior ratio. The centered RMS below is the
population standard deviation of the ten differences. The force error
is the RMS over ten positions and six physical cosmological components
after multiplication by the fixed proposal scales. Plik distance uses
the inverse covariance of its data, as in the [previous analysis](../grid/README.md#which-data-are-sensitive-to-the-change).

| Grid | Max absolute d | Mean d | Centered RMS | Force RMS | Mean Plik distance |
|---|---:|---:|---:|---:|---:|
| Original sparse | 0.06605 | −0.04026 | 0.02277 | 0.05595 | 0.03323 |
| Nested | 0.04206 | −0.01775 | 0.01990 | **0.05098** | **0.02161** |
| Shifted | **0.04045** | −0.01650 | **0.01965** | 0.05190 | 0.02231 |

Shifting nodes cut the maximum absolute difference by 38.8% and
the centered RMS by 13.7%. The latter is more relevant to posterior
ratios. In the $1000\leq\ell<1500$ band the RMS signed contribution
to the Plik difference fell from 0.02769 to 0.01817 for shifted and
0.01724 for nested. In the next band, $1500\leq\ell<2000$, it rose
from 0.00422 to 0.00635 and 0.00585 respectively. Contributions at
different multipoles can cancel. SimAll values did not change at these
positions. A small spectral change could cross a discrete bin elsewhere.

**The shifted grid has a low-multipole trade-off.** For each input,
parameter and spectrum we took the L2 norm of the derivative difference
over multipoles and divided by the norm of the corresponding dense
derivative. The worst case was the TE derivative with respect to
$\omega_c$. It increased from 0.0797% to 0.949% with shifted nodes.
At each input at least 99.89% of the squared difference in that TE
derivative lay below multipole 30. Restricting both norms to
$\ell\geq30$ gave maximum relative TE derivative differences of
0.0933%, 0.0856% and 0.0938% for original, nested and shifted grids.
We verified that the likelihood score vanishes for TE below 30 at
these positions. Low-multipole TE data would require separate validation.

For speed at fixed grid, use cyclic reduction as an opt-in experiment.
The shifted design is a candidate for this Planck combination. Keep
the original sparse grid as a control. Nested nodes merit consideration
when the Plik distance and the force error matter more than runtime.
The ten positions also motivated the grid designs, so their accuracy
on independent cosmologies remains open. The dense integration is a
numerical comparator within ABCMB. No comparison to an independent
solver or new posterior estimate was made here.

## Which operations changed?

All five runs solve the same linear scalar perturbation equations
directly. No emulator or new approximation to the forces is used.
The [implicit derivative method](../IMPLICIT.md) computes the
sensitivities of the implicit stage equations. Here we change the
schedule of the matrix work, the algorithm for its tridiagonal part
or the locations of the directly evolved modes. The baseline uses the
[upstream sparse design integrated with our indexed saves](../grid/README.md).

### Joint factorization

At fixed cosmology and wavenumber the system has the form
$y'=A(t)y$. For a step of length $h$, Kvaerno5 needs linear solves with
$M_i = I - h \gamma A(t_i)$. The last two implicit stage times coincide,
so there are five distinct matrices. The baseline builds the first
matrix for the primal chord iterations, reuses its factors and batches
the other four matrices during differentiation.

`--implicit-mode joint` evaluates all five Jacobians at zero state
and factors them in one mapped operation before the chord iterations.
The five factors are reused in the sensitivity recurrence. This removes
a scheduling boundary without reducing the number of factorizations.
The slopes still depend on earlier stages. The method depends on
linearity in the state, and the solver restricts it to the supported
scalar hierarchy. Avoid this option for forward-only runs because the
extra factors would be built unnecessarily.

### Parallel cyclic reduction

The [Schur decomposition](../../schur/README.md) separates a dense
low-multipole core from the higher moments. In each multipole tail
the new solver handles a tridiagonal matrix $T$. The baseline uses a
batched general inversion. `--implicit-mode cyclic` replaces that
operation for the four **additional tangent stages**. The first
factorization, primal chord solver, adaptive controller and Schur
core inversion stay the same.

To obtain the same local inverse used throughout the step, solve
$TX=I$ with all columns in parallel. At stride $s$, row $i$ has
coefficients $a_i,b_i,c_i$ at columns $i-s,i,i+s$, and right side $R_i$.
Add the rows at $i-s$ and $i+s$ multiplied by $u=-a_i/b_{i-s}$ and
$v=-c_i/b_{i+s}$ to eliminate both neighbours.

$$
a'_i = u a_{i-s},\qquad b'_i = b_i+u c_{i-s}+v a_{i+s},
\qquad c'_i = v c_{i+s}
$$

$$
R'_i = R_i+u R_{i-s}+v R_{i+s}.
$$

All rows update concurrently. Starting at one and doubling the stride
leaves diagonal equations after $\lceil\log_2 n\rceil$ rounds for a
tail of width $n$. Boundary coefficients are zero and padding represents
independent identity rows. This implementation still materializes the
small inverse blocks. It does not claim lower memory consumption.
The structural guard checks dropped entries. The pivot guard rejects
nonpositive or nonfinite pivots. These restrictions matter for
extensions beyond the tested hierarchy.

[Solver changes](../../../../abcmb/utils/fixediter_kvaerno5.py) ·
[Stage derivative and inverse tests](../../../../pytests/test_implicit_jvp.py) ·
[Zhang, Cohen and Owens, Fast tridiagonal solvers on the GPU](https://doi.org/10.1145/1693453.1693472)

### Two node designs

The previous comparison found the largest RMS contribution to the
Plik log likelihood difference in the range $1000\leq\ell<1500$.
The rough relation $k\approx(\ell+1/2)/\chi_*$ with
$\chi_*\approx14{,}000$ Mpc places those modes inside the fourth
interval, $0.02507$ to $0.23313$ per Mpc. The projection has finite
width. Other intervals can contribute through line-of-sight sources
and lensing. This motivated two tests with the massive neutrino active.

* [Nested nodes](nested.json) double the polynomial degree on that
  interval, replacing 35 Chebyshev extrema by 69. The old extrema are
  included to roundoff. The other intervals and the 16 extension
  modes stay unchanged. The 234 modes run in three groups of 78 under
  the existing group limit of 101.
* [Shifted nodes](shift.json) move four nodes each from the first and
  second intervals to the fourth, which gets 43 nodes. The number of
  solves stays at 200 in two groups of 100. Changing the degree
  relocates interior extrema throughout each modified interval.

The transfer grid stays fixed at 2,496 samples. These are empirical
tests of interpolation for one massive neutrino and the specified
Planck configuration. We did not fit a new universal design.
[Generator](designs.py) · [Grid checks](../../../../pytests/test_sparse_planck.py)

## Measurement protocol

The [tested source](https://github.com/irosphis/ABCMB/commit/fe967758cdf022687324671033d264838f967b21)
has Git tree `6ce93e58565daaabd22b0d8adc28e1676550403a`. All timings
in this study come from one Colab Tesla T4 with 15,360 MiB, driver
580.82.07, JAX 0.8.1, Diffrax 0.7.1, BlackJAX 1.3 and FP64. We kept
the [physics and prior settings](../grid/README.md#experimental-design)
fixed, including one 0.06 eV neutrino, 500 output times, lensed spectra
through multipole 2508 and no nonlinear correction. The target combines
full Planck 2018 Plik TTTEEE, Commander TT, original SimAll EE and
the shared priors. There is no lensing reconstruction likelihood.

Each fresh process initializes two chains with 27 parameters and takes
one HMC step with two velocity Verlet updates at step size 0.65.
Smooth forces exclude SimAll. Each endpoint log density includes it.
CPU replay uses the recorded GPU spectra and their derivatives to check
the integrator and acceptance decisions. It does not solve a second
Boltzmann system. We subsequently replay [the same eight physical
positions](points.json) in four pairs, including rejected proposals
from the previous dense run. Warm times include background, perturbations,
projection and lensing, Planck scoring and contraction, with explicit
device synchronization at the stage boundaries. Disk writes are excluded.
The initializer and HMC round are timed separately. The shared compilation
cache and fixed order preclude clean comparisons of cold compilation
across algorithms.

Numerical comparisons include both initial positions, for a total of
ten. The dense reference consists of the archived 601-mode integration
on the same fork, with all the upstream interpolation changes enabled.
The software versions and GPU model match. The reference timings do
not enter this comparison. The baseline check compares its ten outputs
to the previous sparse archive, including the physical inputs, lensed
spectra, their derivatives, likelihood components and force. We do
not use the earlier pre-integration dense result for the grid comparison.

## Reproduce the run

Install the Python, CUDA and ESA data dependencies from the
[previous T4 study](../grid/README.md#reproduction) at this checkout.
Run the following from `research/planck` on a Tesla T4. The input file
records the earlier device, parameter names and JAX and BlackJAX versions.
Use a new output directory, and keep the telemetry host on UTC.

```bash
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cuda,cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/stage-cache"
unset CLIPY_NOJAX
mkdir stage-results
(
  set -eu
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 > stage-results/gpu_samples.csv &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true' EXIT
  bash hmc/stage/benchmark.sh stage-results
)
```

To run only the cyclic solver with fresh initial positions and one
round from the same coordinate generator, use this command in the
same environment. It skips the separate matched comparison.

```bash
python hmc/run_forces.py --grid sparse --indexed-saves --row-major \
    --implicit-mode cyclic --rounds 1 --out cyclic-only
```

To run offline analysis, set `previous` to the prior grid study's `out`
directory or the new archive's `previous` folder. Set `current` to the
five-variant output directory. These commands recompute the figure's
inputs, the [likelihood response](../grid/README.md#why-the-force-changes)
and the [decision checks](replay.json).

```bash
current=stage-results
previous=../previous-grid/out
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/stage/analyze.py "$current" "$previous"
python hmc/stage/sensitivity.py "$current" "$previous" --data data
for label in baseline joint cyclic nested shift; do
    python hmc/replay.py --data data --out "$current/$label" --report "${label}_replay.json"
done
python hmc/stage/plot.py
cd ../..
python -m pytest -q pytests/test_implicit_jvp.py pytests/test_sparse_planck.py
```

The figure reads the committed `measurements.json` beside the plotting
script. The analysis writes local JSON files by default. The CPU test
command passed 27 tests in 95.73 s. The tests include independent dense
stage solves, derivatives with moving time nodes and checks that the
transfer grid and high-wavenumber extension are preserved. The benchmark
and verification scripts require Python assertions to be enabled.
