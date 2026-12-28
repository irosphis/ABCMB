# Moving and frozen projections after CUDA evolution

[Driver](device.py) · [Measurements](device.json) · [CPU comparison](summarize_device.py) · [Evolution and HMC](../operator/device/README.md)

On a 15 GiB Tesla T4 the first integrated CUDA forward path produced two
sets of lensed spectra in **1.871 s** with both caches, or 4.499 s keeping
the native moving radial grid and reusing angular geometry. This is a
forward benchmark. The HMC driver uses the frozen radial table only at
interior positions. Its endpoint evaluation still follows the moving grid.

## Controlled measurements

All four projection variants share the same CPU HyRex background and GPU
perturbation tables for each of the five batches. Each stage was synchronized.
The first pair is for compilation. The remaining pairs are the eight
pre-recorded positions in [points.json](../stage/points.json). Each batch
has two distinct cosmologies, 200 wavenumbers per cosmology, 500 saved
times and 2,496 transfer wavenumbers. The mean cost of background and
transfers was 0.2582 s and that of adaptive CUDA evolution including table
construction was 1.4125 s. Projection order alternated across the warm pairs.

| Projection | First call (s) | Mean projection (s) | Mean sum of stages (s) |
|---|---:|---:|---:|
| Original | 21.926 | 3.0242 | 4.6950 |
| Wigner cache | 14.970 | 2.8286 | 4.4994 |
| Frozen radial table | 14.641 | 0.3908 | 2.0615 |
| Both | 7.245 | 0.2007 | 1.8714 |

Combined warm sums were 1.9792, 1.8413, 1.8329 and 1.8323 s.
The run used [bf2a4b7](https://github.com/irosphis/ABCMB/commit/bf2a4b7634e50a7c0fc155f948c620cc77661d66).
Model preparation took 113.45 s, binding the CUDA operator 3.36 s,
building the Wigner cache 0.89 s and building the radial table 8.77 s.
The first background and evolution calls took 74.50 and 15.58 s.
The angle table occupied 1,322.3 MiB and the radial table 2,470.6 MiB.
The cumulative JAX peak was 4,366.9 MiB. The largest board sample
at 1 Hz was 8,455 MiB. The reported means exclude compilation, setup,
score evaluation, saving and sampling.

The previous [chord benchmark](CHORD.md) measured 7.036 s on ABCMB
and 0.07888 s on DISCO. With the two caches the historical speed ratio
is now 23.7. The old and new ABCMB measurements used different T4
sessions. Only the four projection variants above were timed together.
The DISCO process takes reionization redshift directly. ABCMB still
solves for it from optical depth. The greatest difference in redshift
between this run and the archived reference inputs was 3.56e-15.

## Fixed geometry and a moving integrand

The angular quadrature nodes and Wigner functions do not depend on the
cosmology. The [angular implementation](../projection/angular.py) retains
twelve Wigner families at all 3,761 input multipoles. It tiles the angle
axis and uses a zero-weight reference node for the deflection variance.
The lensing potential, power spectra and correlation functions are
recomputed for every cosmology. A single exponential containing
$-\ell(\ell+1)\sigma^2/2$ is factored from each term. The remaining
exponential factors depend only on angle. All angular operations use FP64.

Switching just the Wigner implementation changed the complete Planck
log likelihood by at most 1.63e-9 on these ten inputs, across both
radial choices. A [full-length CPU check](../projection/angular.json)
on two sets of identical evolved histories gave a relative spectral
Jacobian norm difference of 2.02e-14. The independent small-grid test
covers a padded final tile. The [frozen radial table](../projection/README.md)
uses resampling and FP32 multiplications. It differs from the moving
projection by up to 0.001593 in total log likelihood at these points.
No SimAll bin value changed between the four projections in this sample.

## Common Planck check

The [CLASS protocol](COMBINED.md) uses full Plik TTTEEE, Commander TT
and unmodified SimAll EE, with fixed matched nuisance values and no
additional lensing reconstruction likelihood. Spectra are lensed.
The centered RMS subtracts the mean log likelihood difference over the
ten points before computing the RMS. Each Plik distance is measured
in the binned data metric at the same nuisance values.

| Comparison with tight CLASS | Max absolute log likelihood change | Centered RMS | RMS Plik distance |
|---|---:|---:|---:|
| CUDA, moving grid | 0.48883 | 0.26639 | 0.41088 |
| CUDA, both caches | 0.48851 | 0.26627 | 0.41092 |
| Earlier ABCMB FP32 chord solves | 0.49044 | 0.26676 | 0.41100 |
| Earlier DISCO | 1.55921 | 0.66187 | 0.78469 |

The difference between the two ABCMB numerical paths is small compared
with either code's difference from CLASS. Eight SimAll values differ
between the cached CUDA path and CLASS, and all ten between DISCO and
CLASS. These ten nearby inputs cannot establish a posterior bias, its
absence, or the behavior at prior boundaries.

## Commands

Use the [pinned ABCMB environment](../operator/device/README.md)
from the repository's `research/planck` directory and the output root of
the [archived chord benchmark](CHORD.md) containing `abcmb`, `disco` and
`class`. The CPU script verifies the input arrays and recomputes the
likelihood. After the first pass, omit `--data` to reuse the scored arrays
if their fingerprint matches.

```sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
JAX_PLATFORMS=cuda,cpu python hmc/forward/device.py run/abcmb
JAX_PLATFORMS=cpu python hmc/forward/summarize_device.py run/abcmb \
  "$CHORD" run/results.json --data "$PLANCK_DATA"
```
