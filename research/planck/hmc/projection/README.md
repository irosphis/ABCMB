# Reusing ABCMB line-of-sight radial functions

[Compact profiles](COMPACT.md) · [32-chain Planck analysis](../modax_pe/PLANCK-CHAINS.md) · [Time projection](TIME-PANELS.md) ·
[Four-way T4 replay](ANGULAR-RESIDUAL.md) · [GPU results](measurements.json) · [CPU checks](cpu.json) · [Native HMC endpoints](INTERIOR.md)

For two cosmologies on one Tesla T4, a cached radial table reduced the
time for ABCMB projection and lensing from **3.042 to 0.380 s** for a
forward call and from **6.059 to 1.930 s** for a call with all six
cosmological tangents. These ratios are limited to the spectrum stage.
Each variant reused the same two physical ABCMB perturbation histories
and differentiated inputs. No gradient through the fiducial table is
required. This is a research path outside the default solver.

| Synchronized time per pair | Native | Cached FP32 |
|---|---:|---:|
| Table build including compilation (s) | — | 7.008 |
| First forward projection and lensing (s) | 24.758 | 14.953 |
| Mean of four warm forward calls (s) | 3.042 | 0.380 |
| First call with six spectral derivatives (s) | 56.655 | 38.268 |
| Mean of four warm calls with derivatives (s) | 6.059 | 1.930 |
| Cumulative JAX peak through each variant (MiB) | 2593 | 5063 |

The separate FP32 forward timings were 0.079 s for the unlensed
projection and 0.303 s for the spline and lensing. The latter accounts
for 79% of the split execution time. Separating calls changed the
lensed spectra by at most 2.6e-13 microkelvin squared. The [DISCO
reference](../forward/README.md) took 0.00916 s for its combined
projection and lensing in a different T4 session with varying inputs.
Its numerical approximations and software environment differ. The
remaining ratio of about 41 for this stage is indicative only.

These times exclude model preparation (110.57 s), CPU background
and transfer (141.96 s), GPU perturbations (313.75 s), scoring and
sampling. The first three are one-off measurements including compilation
for the initial pair and tangents. The four warm projection calls reuse
fixed inputs. The GPU table uses 2,470.6 MiB. It changes the two full
Planck log likelihoods by -0.0000065 and -0.0001994. The largest
relative force difference is 0.0004804. Neither SimAll value changed.

**Failure at the next precision.** After the FP32 result was saved,
the FP64 cache build failed on the 15,360 MiB T4. XLA reported 9.65 GiB
for the build and the allocator could not supply a 4.83 GiB allocation.
The largest sampled usage during the entire run was 10,507 MiB.
The trace cannot isolate allocator fragmentation from compiler layout
or workspace overhead. The FP64 timing is missing for that run. A [six-part retry](#bounded-allocations-for-fp64) completed both precisions. The commands below
include the failing attempt. To run only the completed configuration,
omit `float64` from `--tables` and score just `float32.npz`.
The CPU FP64 results use streamed tiles.

## Reuse the radial functions by changing variables

ABCMB's line-of-sight integral contains four smooth source fields
$S_a(k,\chi)$ and four rapidly oscillating functions $R_{\ell a}(k\chi)$.
The source grid depends on the cosmology. Calling the displacement from
the observer $\chi=\tau_0-\tau$, choose the first seed as a fixed reference
and define $s=\chi_{\rm early}/\bar\chi_{\rm early}$. Then

$$
\chi=s\bar\chi,\qquad k=\bar k/s,\qquad k\chi=\bar k\bar\chi,
\qquad d\ln k=d\ln\bar k .
$$

A discrete projection for each channel is

$$
\Delta_{\ell a}(\bar k/s)\simeq
\sum_j R_{\ell a}(\bar k\bar\chi_j)
\,s\,\bar w_j\, S_a(\bar k/s,s\bar\chi_j).
$$

Here $\bar w_j$ includes the reference $1/(aH)$ and ABCMB's quadrature
weight. The three temperature contributions are added before forming
TT and TE. The primordial power uses the physical wave number. ABCMB
still supplies all four sources, the radial functions, the spline in
multipole and the full lensing calculation. The fixed radial functions
are passed as run-time data and excluded from differentiation. The
scale, smooth source fields, interpolation weights, primordial spectrum
and lensing calculation keep their derivatives. The implementation uses
a six-point Lagrange stencil independently along each source axis.

The change of variables is exact on a continuum with transformed
bounds. The finite rule changes sampling points, uses short extrapolation
at the edges and shifts the finite wave number cutoffs. The derivative
uses the selected local stencil. It can jump when a stencil changes.
Agreement at the reference point alone cannot verify the moving-grid
derivative. Large parameter displacements may require a wider physical
source grid or a different choice of reference. Do not rebuild the table
from a moving chain state and silently ignore its dependence.

## Storage

The lensing calculation uses 130 interpolation nodes across multipoles
extending to 3762 and returns TT, EE, BB and TE through 2508. The four
radial channels on 2,496 wave numbers and 499 source times need 4.825 GiB
in FP64, half that in FP32. In the first CPU trial, a full contraction
and its derivatives exceeded the 16 GiB host budget after table creation.
The revised kernel contracts 32 wave numbers at a time. The streamed
version recomputes the radial data for each call and stores no full
table. Each logical FP64 tile is 63.35 MiB. That number excludes source
fields, transient arrays, lensing and derivatives. The cached mode keeps
the entire table on device. Both modes use the same tiled contractions.

## Numerical checks on CPU

[Selected multipoles](selected.json) · [All lensed spectra and derivatives](cpu.json) · [Error decomposition](origin.py)

At 17 selected unlensed multipoles the largest absolute normalized
TT, TE and EE differences at the fiducial point were 1.50e-14, 5.39e-15
and 1.10e-14. At the other point, $s=0.9987107681$, they were 5.42e-6,
3.78e-6 and 7.21e-7. The normalization for TE is the geometric mean of
TT and EE. The following results include all 130 nodes, lensing and
all six cosmological derivatives. Each comparison uses two input
cosmologies from the [fixed seed file](../stage/points.json), the
200-mode perturbation grid, FP64 cyclic evolution and the same full
Planck target. Lensing reconstruction is off. The maximum spectral
derivative error is the largest relative L2 difference over multipoles,
taking the maximum over parameters, spectra and seeds. The force uses
physical gradients scaled to proposal units, excluding the SimAll lookup.

| Projection | Table and multiply | Max absolute log likelihood change | Max relative derivative error | Max relative force error |
|---|---|---:|---:|---:|
| Shared | FP64 | 0.000216 | 0.008252 | 0.000481 |
| Shared | FP32 | 0.000163 | 0.008251 | 0.000447 |
| Transposed on long waves | FP64 | 0.000340 | 0.000794 | 0.000489 |
| Transposed on long waves | FP32 | 0.000288 | 0.000796 | 0.000456 |
| Transposed and tapered | FP64 | 0.000457 | 0.000711 | 0.000495 |
| Transposed and tapered | FP32 | 0.000404 | 0.001078 | 0.000464 |

The largest discrepancy for the shared FP64 table was the baryon
density derivative of TT at the second point. Multipoles 2–29 account
for 99.9928% of its squared residual. At the fiducial point the intrinsic
source derivatives cancel between projections because interpolation
there is the identity. We compared the native quadrature, a quadrature
with just the wave numbers rescaled, and the full transformation.
At $\ell=2$, the difference in the unlensed TT derivative per unit
$\omega_b$ is [27.1731](origin.json) in microkelvin squared.
The wave number shift contributes 0.6642 and the time quadrature 26.5089.
The lensed residual is 27.1730.

For the first 128 long waves, the alternative rule interpolates the
radial kernel at the original physical distances. To avoid forming one
kernel per cosmology it applies the transpose of the interpolation
stencil to the sources and their original integration weights,

$$
\sum_i w_i S_i\sum_j P_{ij}R_j
=\sum_j R_j\sum_i P_{ij}w_i S_i .
$$

The [time contribution](origin_long.json) falls to 0.000139 at
the quadrupole. On short waves the rapid radial oscillations make
this interchange inaccurate at the given resolution. A [second
experiment](origin_taper.json) restores native wave numbers on the
longest waves, using a smooth quintic ramp toward full scaling by
node 128. Its total residual at the quadrupole is 0.1140.
The additional complexity did not improve the force on these two points.
Neither variant is selected for HMC. The cached HMC experiment uses
the original shared rule only for interior kicks and the native
projection at both ends. The two seeds provide no bounds far from
the reference, and small changes can cross SimAll bin boundaries.

## Reproduction

Use the [locked Planck setup](../README.md), a fresh output directory
and the commands below from `research/planck`. The [T4 run](https://github.com/irosphis/ABCMB/commit/ef43cc59814639874ce893d3e61153eebc8b9087)
used the original shared rule. The later CPU variants and HMC hook
are in [489f674](https://github.com/irosphis/ABCMB/commit/489f67496b920d4a1d5f590387aeada32fe8f377).

```sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
mkdir projection-results
out="$PWD/projection-results"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 > "$out/gpu_samples.csv" &
monitor=$!
JAX_PLATFORMS=cuda,cpu python hmc/projection/validate.py --data data --out "$out/projection" \
    --host --forward --split-forward --repeats 4 --tables float32 float64
kill "$monitor"
python hmc/projection/assess.py "$out/projection/native.npz" "$out/projection/float32.npz" \
    "$out/projection/float64.npz" --output "$out/assess.json"
python hmc/projection/results.py "$out" --output measurements.json
```

For the CPU checks, the reference file is the FP64 result in the
[precision comparison](../precision/README.md). The original run
retained the computed ABCMB states locally across the projection checks.
These commands regenerate them as needed without serialized model files.

```sh
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/projection/capture.py sources.npz
python hmc/projection/check.py sources.npz selected.json
python hmc/precision/check.py --data data --out precision-check
mkdir cpu
for run in shared long taper
do
  options=()
  prefix=""
  if [ "$run" != shared ]; then options+=(--low 128); prefix="$run-"; fi
  if [ "$run" = taper ]; then options+=(--taper); fi
  python hmc/projection/origin.py "$run-origin.json" "${options[@]}"
  python hmc/projection/validate.py --data data --out "$run-results" --skip-native \
      --stream --tables float64 float32 "${options[@]}"
  for dtype in float64 float32
  do
    cp "$run-results/$dtype.npz" "cpu/$prefix$dtype.npz"
  done
done
python hmc/projection/assess.py precision-check/fp64.npz cpu/*float*.npz --output cpu.json
```

## Bounded allocations for FP64

The original failure occurred during construction, before the first FP64
contraction. With `--parts 6`, each of six allocations contains 13 of
the 78 wave tiles, or 823.5 MiB in FP64. The builder synchronizes after
each allocation, passes a tuple of arrays into the compiled projector
and concatenates only the much smaller projected outputs. This limits
individual requests and temporary storage. The total number of stored
radial elements stays the same. The HMC driver uses six parts for the
optional FP64 cache. The validation script defaults to a single part
to reproduce the initial experiment.

The six-part CPU run completed on a 16 GiB host. At the two seeds,
the lensed spectra and all Planck components matched the streamed FP64
rule exactly. Maximum absolute differences were 2.78e-11 in the spectral
Jacobian and 4.15e-10 in the physical gradient. The [T4 retry](segments.json) completed both table precisions including
all six spectral derivatives. Use [revision 0f17792](https://github.com/irosphis/ABCMB/commit/0f177923d0f87bd15841fcc448839c2deae351ab)
and add `--parts 6` to the GPU command above. The complete run used the
same protocol as the first attempt on a fresh T4, with FP32 before FP64.

| Time per pair (s) | Native | Six parts FP32 | Six parts FP64 |
|---|---:|---:|---:|
| Build including compilation | — | 8.626 | 7.042 |
| Warm forward | 2.929 | 0.391 | 0.443 |
| Warm with six derivatives | 6.220 | 2.030 | 2.287 |
| Cumulative JAX peak (MiB) | 2593 | 5163 | 7534 |

The highest device memory sample was 10,511 MiB. Both runs returned
exactly the same FP32 cached spectra, Jacobians, likelihood components
and forces. The T4 native controls differed by up to 8.51e-11 in a
likelihood component across the sessions. Cache storage in FP64
alone did not resolve the moving-grid derivative discrepancy. Maximum
relative Jacobian errors were 0.008242 in FP32 and 0.008252 in FP64.
Maximum absolute Planck log likelihood changes were 0.0001994 and
0.0002158. Both SimAll values were unchanged. The FP64 cache was
6.60 times as fast as native in the forward call and 2.72 times as
fast with derivatives. Reuse explains most of the gain in this stage.
The tabulated projections remain opt-in research code.
