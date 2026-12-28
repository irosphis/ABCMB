# Shared stage matrices on the forward path

[Single-factor forward result](CHORD.md) · [Full numerical report](combined.json) · [Forward driver](combined.py) · [Independent CLASS inputs](class_anchor.py) · [Earlier controls](README.md)

**Building the five implicit matrices eagerly costs more in a forward
call than it saves.** On one Tesla T4, the ABCMB control took 14.61 s
per pair. Moving the background to CPU and caching projection saved
5.84 s, but eager factorization spent 5.02 s more on perturbations.
The net gain was 5.7%. Compressing the Jacobian then made the full
call 2.6% slower than the control. We keep these choices opt-in.

![Forward stage costs and differences to CLASS](combined.png)

## Timing breakdown

Seconds per pair, means over four warm pairs. DISCO uses a separate
fused call for its total. Each ABCMB total is the sum of synchronized
stages. The two programs ran sequentially in the same Colab session.

| Solver | Background | Perturbations | Projection and lensing | Total | Time / DISCO |
|---|---:|---:|---:|---:|---:|
| ABCMB control | 3.438 | 8.086 | 3.090 | 14.614 | 199 |
| Shared, native | 0.294 | 13.103 | 3.072 | 16.469 | 224 |
| Colored, native | 0.234 | 14.368 | 3.063 | 17.665 | 240 |
| Shared, cache | 0.294 | 13.103 | 0.390 | 13.787 | 188 |
| Colored, cache | 0.234 | 14.368 | 0.389 | 14.991 | 204 |
| DISCO | Included in ODE | 0.0632 | 0.00890 | 0.07347 | 1 |

In a differentiated call the implicit JVP needs all five distinct
matrices even if the primal solver originally used only one. Sharing
them saved [23% of perturbation time for gradients](../shared/README.md).
In a pure primal chord solve, ABCMB can reuse one preconditioner. The
four new factorizations, their data movement and changed iteration
pattern outweigh the saved RHS calls. The colored implementation
compresses the number of probe directions by 72% but also adds
gathers, packing and a runtime consistency check. Its 9.7% higher
perturbation time relative to shared is the measured net effect.
We have not timed each of those operations separately.

The first calls include compilation. ABCMB setup took 116.14 s.
The first control, shared and colored calls took 279.68, 253.55
and 129.93 s. Cache construction added 7.45 s and stored 2,470.6 MiB.
The sequence reuses previously compiled stages so the first-call
numbers are order dependent. Peak ABCMB JAX allocator use was
3,170.1 MiB. The highest one-second sample across both processes
was 8,587 MiB on a 15,360 MiB T4 with driver 580.82.07.
DISCO grid setup took 369.38 s and its first fused call took 9.53 s.
The four fused calls took 116.7, 58.1, 61.3 and 57.8 ms. The slowest
is included. The full session consumed 0.55 Colab compute units.

## Accuracy at the same ten physical inputs

Each entry compares with the tight CLASS grid. Centered RMS is the
standard deviation of the ten signed likelihood differences, removing
a common offset. The last column counts changed SimAll scores.

| Method | Max absolute Δ log L | Centered RMS | RMS Plik distance | SimAll changes |
|---|---:|---:|---:|---:|
| CLASS, base | 0.47289 | 0.16394 | 0.23737 | 7 |
| CLASS, refined | 0.04839 | 0.02245 | 0.02938 | 2 |
| ABCMB control | 0.49077 | 0.26688 | 0.41095 | 8 |
| Shared or colored, native | 0.48824 | 0.26629 | 0.41081 | 8 |
| Shared or colored, cache | 0.48794 | 0.26618 | 0.41085 | 8 |
| DISCO | 1.55923 | 0.66186 | 0.78469 | 10 |

ABCMB was closer to the common CLASS calculation in both
aggregate metrics. Moving from the refined grid to the tight grid
changed the centered RMS by 0.02245 for CLASS itself. The additional
neutrino convention check on the base CLASS grid had centered RMS
0.04511. Recombination, integration and lensing differences remain.
No speed ratio at equal solver error follows from these ten points.

The GPU spectra from shared and colored were bitwise identical
for all ten points, both with and without the cache. The largest
absolute Planck log likelihood change from control to shared with
native projection was 0.0027445. Moving from shared native to shared
with the table changed it by up to 0.0015922. Neither change altered
a SimAll value. The [HMC pilot](../projection/INTERIOR.md) keeps the
native projection and the original lowE table at both endpoints.

### Six-direction derivative check

A [separate CPU run](colored-jvp.json) compared the shared and colored
implementations at the two seeds using the full native projection.
The largest relative spectral Jacobian L2 difference was 1.51e-5.
The scaled force had relative difference up to 0.001162 and maximum
absolute per-coordinate difference 0.001946. The maximum absolute
log likelihood change was 0.000237. Both lowE values stayed unchanged.
These are comparisons between two implementations of the same
derivative. They do not establish absolute gradient accuracy. CPU
agreement is numerical even though the GPU primal comparison was
bitwise identical. The GPU experiment measured no colored gradients.

## What each call computes

All modes start at the same frozen [two-chain positions](../stage/points.json).
The first two points are seeds. Four more pairs are positions from two
trajectories. This is a local check on ten inputs and includes no additional
posterior sampling. All times come from synchronized calls. The initial
pair is excluded from warm timings and included in the accuracy checks.

* **Control** uses the cyclic implicit option with GPU background and
  native projection. Its primal solve uses the frozen first-node
  preconditioner and six chord updates per stage.
* **Shared** computes the background and reionization inversion on
  CPU, including transfers in the timing. It uses the [shared FP64
  stage algorithm](../shared/README.md) on GPU.
* **Colored** follows the shared method with compressed assembly of all
  five node matrices. The 25 core columns have individual directions.
  Three colors cover the tridiagonal multipole tails. An additional
  deterministic probe checks the assumed pattern at runtime. This gives
  29 directions in place of the full 103. For the 100 active equations
  before fluid switches, three additional rows in the 103-component
  state are inactive. The layout stays fixed over the trajectory.

The first two optimized paths use one [six-part FP32 radial
table](../projection/README.md) built at the first cosmology.
They keep perturbation evolution, the controller, lensing and the
final output in double precision. The same table serves all ten
inputs. Each call also times native projection of exactly the same
perturbation histories afterwards. The native figures add that time
to the already measured background and perturbation times. No
additional background or perturbation solve is counted. The controls
run in alternating order across warm pairs. No mode changes the
physical wave-number grid or tolerances relative to its ABCMB control.

### Why compression is possible

Let $J$ be the Jacobian of a scalar mode and $P$ the matrix with one
column per color. Set $P_{ic}=1$ if column $i$ has color $c$ and zero
otherwise. Each allowed entry of a row has a distinct color. Thus
$J_{ri}=(JP)_{r,c(i)}$ on the assumed sparsity pattern. The implementation
collects the core, adjacent ports and three diagonals without reconstructing
the full matrix. It uses the existing cyclic tail inverse. A separate
direction $v_i=\cos(1+i\sqrt{2})$ compares a true JVP with the
reconstructed product. One probe can miss cancellation. Structural
checks during model preparation and full-matrix tests remain necessary.

### Accuracy reference and units

The [separate DISCO process](disco_reference.py) uses the frozen
ABCMB-derived reionization midpoints from the previous T4 run.
The script verifies the midpoints and the other inputs against the
new ABCMB output, point by point. CLASS also receives these midpoints.
DISCO and CLASS skip the inversion from optical depth. ABCMB solves
it afresh. See [the original protocol](README.md) for the reference
versions, conventions and approximation differences.

The [independent CLASS calculation](class_anchor.py) uses upstream
[revision e858083](https://github.com/lesgourg/class_public/commit/e85808324f51fc694d12e3ed7439552a3c3f9540)
with HyRec, linear lensing, a flat background, one neutrino of mass
0.06 eV and the common physical input parameters. Its three grid
levels successively increase the hierarchy limits and wave-number range
and refine time, transfer and multipole sampling. The tight setting has
photon, polarization, massless and massive neutrino limits of 30, 20,
33 and 33, respectively. The complete inputs and wall times are in
the JSON report. Reference CPU timings shared resources with other jobs
and are excluded from all speed ratios.

For CLASS the radiation convention uses $T_{\rm ncdm}/T_\gamma=0.71611$
and $N_{\rm ur}=3.046-[0.71611/(4/11)^{1/3}]^4$. ABCMB obtains the
massless share from the early numerical energy density. DISCO uses
$N_{\rm ur}=2.046$ and its own mass-to-temperature conversion. The
extra CLASS run changes only these neutrino inputs on the base grid.
It probes sensitivity to this convention and cannot isolate all
differences in neutrino dynamics or recombination.

The scoring code consumes raw lensed $C_\ell$ in microkelvin squared,
ordered TT, EE, BB, TE through 2,508. It converts CLASS's dimensionless
$D_\ell$, checks the file header and reorders columns. Every point uses
the same 21 nuisance values across solvers. The likelihood includes full
Plik TTTEEE, Commander TT and the original SimAll EE. Lensing
reconstruction is off. The common prior cancels and is checked separately.
TE errors in the JSON include absolute differences in both $C_\ell$
and $D_\ell$. Normalized TE errors use $\sqrt{C_\ell^{TT} C_\ell^{EE}}$
to avoid singularities at sign changes.

In addition to the log likelihood difference, we report the RMS
distance between spectra in Plik's binned data space. For fixed nuisance
parameters, the Gaussian likelihood is quadratic. For each pair of
spectra $a,b$ we compute

$$
d^2=8\log L_{\rm Plik}((a+b)/2)
 -4[\log L_{\rm Plik}(a)+\log L_{\rm Plik}(b)].
$$

This quantity uses the experimental covariance and is insensitive to
cancellation against the observed sky residual. The midpoint formula
has a numerical floor for nearly identical spectra. No midpoint
approximation is applied to Commander or SimAll.

## Reproduction

Use the [ABCMB environment](../README.md) and the isolated
[DISCO environment](reference.txt). The [benchmark source revision](https://github.com/irosphis/ABCMB/commit/ac9ded5b95c5a271d6e98169eced8b94fdd90f59)
is pinned. The current branch adds analysis scripts and an optional
chord experiment. Use the default driver options to replay this run.
The scripts expect separate JAX environments with CUDA 12 for ABCMB and
CUDA 13 for DISCO. Use one accelerator and isolate each environment's
library and binary search paths. The ABCMB process also needs CPU access.
Run from the repository root to obtain the reference executable.

```sh
git clone https://github.com/lesgourg/class_public.git class-reference
git -C class-reference checkout --detach e85808324f51fc694d12e3ed7439552a3c3f9540
make -C class-reference -j4 class
export CLASS_EXE="$PWD/class-reference/class"
cd research/planck
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset CLIPY_NOJAX
```

Use the frozen [control inputs](README.md#reproduction) in
`variants/abcmb/inputs.npz` or the archive's `out/abcmb/inputs.npz`.
The reference reads redshifts before ABCMB recomputes them.
Starting with an empty directory, the ABCMB command can also run
first and supply `out/abcmb/inputs.npz` directly. This reverses the
order of the two processes.

```sh
env -u PYTHONPATH "$REF_PYTHON" hmc/forward/disco_reference.py variants/abcmb/inputs.npz out/disco
JAX_PLATFORMS=cuda,cpu python hmc/forward/combined.py out/abcmb
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/forward/class_anchor.py "$CLASS_EXE" out/abcmb/inputs.npz out/class
python hmc/forward/summarize_combined.py out --data data --output hmc/forward/combined.json
python hmc/forward/plot_combined.py
python hmc/forward/check_colored.py cpu --data data
python hmc/projection/assess.py cpu/shared.npz cpu/colored.npz --output hmc/forward/colored-jvp.json
```

With the saved archive and NumPy, omit `--data` to replay the score
differences and timings using the saved component and midpoint values.
The replay checks a fingerprint of the inputs and spectra. Recomputing
the scores from scratch needs the original Planck likelihood files.
