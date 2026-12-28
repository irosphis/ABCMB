# Adaptive scalar evolution on one CUDA stream

[Measurements](adaptive.json) · [Hierarchy](hierarchy.cu) · [Evolution](evolve.cu) · [JAX binding](stages.py) · [HMC driver](../../run_forces.py)

Two chains took 27.12, 25.65 and 24.51 seconds per round on a Colab
Tesla T4. Each chain proposed one two-step trajectory per round. The
pair shares two new batched gradient evaluations, one at the interior
point and one at the candidate. Four of the six proposals were accepted.
This is a timing pilot. It provides no parameter constraints or ESS estimate.

The last two rounds averaged 25.08 s, versus 49.67 s in the
[earlier pilot](../../projection/INTERIOR.md). These are separate sessions.
Both runs used full Plik TTTEEE, Commander TT, original SimAll EE and
21 nuisance parameters, including one shared calibration. Lensed spectra
were evaluated without the additional lensing reconstruction likelihood.
The new evolution changes the numerical solution at both endpoints. The
Metropolis test accounts for raw lowE and the approximate interior force.
It does not correct a change of the endpoint Boltzmann solver.

## Design

At fixed cosmology, time and wavenumber the 103 scalar perturbations obey
a linear system. In the ordering of the reference species the operator is

$$
A(t,k)=D(t,k)+U(t,k)V(t,k)+C(t,k).
$$

Here $D$ contains independent tridiagonal hierarchies. The four feedback
channels in $V$ supply the metric derivatives, velocity slip and polarization
source. The sparse correction $C$ acts from frozen massive-neutrino moments
into fluid rows. The code evaluates those terms in the field. In the
implicit stage slope solve the frozen rows of the right-hand side and
solution vanish. This permits omission of $C$ from this particular inverse.
It would be wrong to omit it from a solve with arbitrary right-hand sides.

One JAX stage tabulates 60 background coefficients per cosmology on
10,254 padded knots in log scale factor. Every stage interpolates six
knots at its own time. A 128-thread CUDA block advances one independent
$(b,k)$ through the Kvaerno5 stages. The block evaluates the radiation
and fluid switches at the actual stage times, retains the PID controller
and rejection loop, clips at the radiation jump, and samples 500 output
times with cubic Hermite interpolation. Only the 25 required scalar
components cross the kernel boundary in compact mode. The first twelve
steps of the [previous prototype](../LOCAL.md) excluded the later regimes.

With $s=\gamma\,\Delta t$, the method solves
$(I-sA)f=A b$ for the slope and performs residual correction in FP64.
Parallel cyclic reduction on $I-sD$ and a pivoted four-dimensional
Woodbury solve share a factorization between right-hand sides. At a
single stage the differentiated equation is

$$
(I-sA)\,df=(dA)(b+sf)+A(db+f\,ds).
$$

The implementation propagates the moving start, the time shifts of
the interpolation polynomial and the moving output times. Like the
reference it follows primal controller decisions without differentiating
the PID scale factor. A separate JAX stage reconstructs the perturbation
table and its tangents. The four columns cover physical baryon and CDM
densities, reduced Hubble rate and optical depth. The primordial amplitude
and tilt enter later. The binding accepts explicit forward directions.
It does not define an unrestricted reverse-mode rule for the foreign call.

The opt-in path is specialized to this fork's flat scalar LCDM settings
and hierarchy lengths. It cannot infer the equations of new species.
Code changing the scalar equations must also update and recheck the
specialization. A nonzero status, missing saves or nonfinite outputs
interrupt the pilot. The original JAX solver remains available.

## Cost

The [standalone benchmark](bench.py) uses two fixed points, 200 modes
per point and the same background inputs on device. It excludes background
preparation, table reconstruction and projection. Each warm number is
the median of four synchronized calls. First-call times include NVRTC.

| Work for both points | First (s) | Warm (s) |
|---|---:|---:|
| Twelve fixed early steps only | 0.965 | 0.0273 |
| Complete adaptive forward | 2.989 | 1.403 |
| Complete adaptive forward and four directions | 5.600 | 3.960 |

The adaptive calls took 220,507 trials including 22,228 rejections, with
a maximum of 888 trials in one mode. The primal arrays agreed bitwise
between the two CUDA kernels in this test. The integrated run below
computes new inputs from the actual sampler positions and transfers
the host background, so the exact controller counts can differ.

| Integrated HMC stage, median of three pairs | Interior (s) | Endpoint (s) |
|---|---:|---:|
| CPU background and transfers | 3.385 | 4.633 |
| GPU encoding, evolution and table reconstruction | 4.137 | 4.126 |
| GPU projection with lensing | 1.853 | 5.686 |
| GPU Planck and force contraction | 0.0142 | 0.0131 |

The frozen radial cache uses FP32 only inside the trajectory. Both
endpoints use the original moving radial grid. Evolution and lensing
use FP64. From model preparation through initialization took 464.6 s.
The third round finished at 539.3 s from that start. These figures
exclude environment and likelihood loading. JAX reported a peak of
5,068.5 MiB in use. The maximum whole-board sample at 1 Hz was 9,475 MiB
of 15,360 MiB. The latter includes allocations outside JAX and may miss
short peaks. This end-to-end driver still orchestrates stages in Python.

## Checks

* Across 7,200 matrices covering all four switch regimes, the maximum
  $|A_{ij}-A^{\rm JAX}_{ij}|/(1+|A^{\rm JAX}_{ij}|)$ was
  $1.36\times10^{-15}$ with direct coefficients and
  $7.66\times10^{-7}$ with 512 knots per e-fold. The largest interpolation
  difference was in baryon drag. A separate 2,048-knot calculation is
  recorded in the JSON. All timings use 512.
* Against full CPU JAX histories on the same two inputs, the global
  relative Euclidean difference was $9.50\times10^{-8}$ for the
  state and at most $5.54\times10^{-6}$ across the four derivative
  columns. The worst single-mode derivative difference was about
  $1.3\times10^{-3}$. Trial counts changed in 220 of 400 modes, by
  as many as 64 trials. The numerical trajectories agree despite different step sequences.
* At [ten fixed positions](../../stage/points.json), the largest absolute
  change in the summed Planck log likelihood versus the shared JAX
  evolution was 0.001483 and the centered RMS was 0.000633.
  SimAll occupied the same bins at those particular points.
  Maximum absolute $D_\ell$ changes in TT, EE, BB and TE were
  0.00622, 0.000183, 0.000000335 and 0.000583 microkelvin squared.
  The maximum relative norm change of a spectral derivative was
  $1.83\times10^{-7}$ and the largest absolute change in one force
  coordinate after proposal scaling was 0.00256.
* [CPU replay](../../replay.py) recomputed the Planck scores and
  trajectory from the saved spectra and Jacobians. It reproduced all
  six decisions within $2.4\times10^{-12}$ in acceptance probability.
  Removing just the SimAll difference from the test would have changed
  **two decisions** with the same draws. CPU clipy checks the interface here. It shares code with the GPU version and does not supply an
  independent implementation of the Planck likelihood.

## Reproduction

The integrated run used source commit
`dfec621e1357d9e9f2e5a93ed2bd751f947ac068`, JAX 0.8.1 with
CUDA 12 and a Tesla T4, driver 580.82.07. Install the
[Planck dependencies and data](../../README.md), JAX CUDA 12 wheels
including NVRTC, a C++17 compiler and CuPy 13.6 for the standalone
benchmark. The ESA baseline R3.00 archive SHA-256 is
`0b73171e3acc671c28184466a45485a2d1c1d93676b832abdfe688c7b04024e6`.
Run from the repository's `research/planck` directory. Use a fresh
output directory and the data root containing `baseline/plc_3.0`.

```sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
D=hmc/operator/device
JAX_PLATFORMS=cpu python "$D/check_matrix.py" matrices.json
JAX_PLATFORMS=cpu python "$D/bench.py" inputs
python "$D/bench.py" inputs --out gpu
JAX_PLATFORMS=cpu python "$D/audit.py" cpu
JAX_PLATFORMS=cpu python "$D/audit.py" cpu --gpu gpu > history.json
python hmc/stage/points.py frozen
```

Use the frozen positions directory described in the
[stage benchmark](../../stage/README.md). The last option performs the
matched evaluations after sampling. It can be omitted for the pilot alone.

```sh
JAX_PLATFORMS=cuda,cpu python hmc/run_forces.py --data "$PLANCK_DATA" \
  --out pilot --grid sparse --implicit-mode shared --indexed-saves \
  --row-major --cuda-evolution --host-background --compact-history \
  --steps 2 --rounds 3 --interior-table float32 --positions-from frozen
JAX_PLATFORMS=cpu python hmc/replay.py --data "$PLANCK_DATA" --out pilot \
  --report replay.json
python "$D/compare.py" pilot shared > matched.json
```

The final command needs a directory from an otherwise matching run of
the shared implicit solver without `--cuda-evolution`. The raw data used
here predate the CUDA solver and were checked for matching inputs, scales,
grid dimensions and prior values.
