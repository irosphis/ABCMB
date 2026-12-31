# Project optical time dependence before expanding transfer waves

[Time basis](time_panels.py) · [Forward path](common_grid.py) ·
[Capture](../modax_pe/time_inputs.py) · [Radial and Planck replay](../modax_pe/time_replay.py) ·
[Physical saves](../modax_pe/PHYSICAL-SAVES.md) · [Wave products](SOURCE-PRODUCT.md)

## Which operation changes

ABCMB still integrates all 200 scalar modes and retains all 500 physical
save times. The observer is excluded from the optical sum. On the common
grid let $S$ denote weighted sources, $R$ one radial block and $Q$ a
fixed matrix with orthonormal columns. The new approximation is

$$
RS \simeq (RQ)(Q^\mathsf{T}S),\qquad
\|RS-RQQ^\mathsf{T}S\|_F
\le \|R(I-QQ^\mathsf{T})\|_F \|(I-QQ^\mathsf{T})S\|_F .
$$

The bound follows from idempotence of the complementary projector
in exact arithmetic. It concerns transfers, with no guarantee on
nonlinear likelihood changes. The moving wave interpolator is linear
in the fields and independent of the time index. Its action commutes
with the time projection. This lets us pay for the source projection
at **62 sparse modes once per cosmology**, before forming 2,112 dense
waves. The radial side is projected once per run and reused by all
chains. The lower 384 common wave rows and the moving 128-wave
correction keep the original time sum. The optical change does not
apply to the lensing potential.

The 499 by 224 matrix retains time indices [0,80) and [320,384)
individually, covering narrow recombination and reionization structure.
Split [80,320) into seven contiguous panels and [384,499) into three
using NumPy array_split. Each panel contributes eight orthonormal
discrete polynomial columns on uniform **index** coordinates. Only
its own times enter each moment. The rule was chosen by inspecting
two exploratory rows and frozen for the replay. It is independent
of sampled parameters and has no fitted weights.

### Reproducible time basis

The first host replay used reduced QR of Legendre columns. Forcing
the Haswell and SkylakeX OpenBLAS implementations on the same host
gave different byte digests for Q. That is a problem for restart
checks even when two bases span the same space. For a panel of length
$n$, take $x_i=2i+1-n$ for $i=0,\ldots,n-1$. Evaluate the discrete
Gram polynomials using integer arithmetic before column normalization.

$$
G_0=1,\quad G_1=x,\quad
G_{j+1}=(2j+1)x G_j-j^2(n^2-j^2)G_{j-1}.
$$

Dividing $G_j$ by $(2j-1)!!$ gives the monic three-term recurrence
with coefficient $j^2(n^2-j^2)/(4j^2-1)$. Each squared norm is
accumulated exactly before forming its FP64 square root. The new
digest was identical with both OpenBLAS implementations. Tests
compare the projectors, independent of column sign, at lengths
34, 35, 38 and 39. No basis is learned from sky data.

Temperature uses three projected radial families. For E polarization
the factor $\chi^{-2}$ must be **inside** the time projection. Cache
a fourth radial table $(R_0/\chi^2)Q$ and retain the angular factor
and $\sqrt{6}/k^2$ outside. Both T and E then consume the same
polarization moments. Per affected radial row, 3 × 499 entries
become 4 × 224. Geometry, the basis change and final wave reduction
use FP64, the stored tables and dense products use FP32. This path
uses the four separate source products. The full-grid control uses
the same precision and products.

## Measurements on saved physical positions

[Input manifest](time-inputs-host.json) · [Time and node errors](time-radial-host.json) ·
[Component scores](time-scores-host.json) · [Streamed construction](time-stream-host.json)

A CPU-only JAX 0.8.1 run used 32 cosmologies from 32 chains, spread
over the held-out interval. Each pair used FP64 perturbations with
direct physical saves, panelled Saha evolution, Gauss opacity cells
and pivoted thermal solves. The calculation uses the common grid of
the recorded fiducial model. Both methods share the moving low-wave
correction and the linear potential spectrum. The primary nodes pass
through quintic interpolation, angular lensing and the three real
Planck likelihoods with the saved nuisance parameters. Reconstruction
is disabled.

| CPU measurement | Full time sum | Projected |
| --- | ---: | ---: |
| Cached radial bytes | 1,558,987,776 | 977,873,664 |
| XLA temporary bytes for this contraction | 99,549,600 | 78,593,792 |
| First call including compilation, seconds | 4.365 | 2.819 |
| Warm median seconds per 16 cosmologies | 1.1214 | 0.4758 |

This measures **only the high-wave reduction** with ready weighted
fields. It excludes thermal evolution, perturbations, resampling,
low waves, lensing and scoring. Two groups of 16 used ABBA then
BAAB, synchronized after every evaluation. Both group means improved,
with a median paired ratio of 2.35. These few CPU timings include
host scheduling variability. Building the full cache took 65.8 s
and deriving the second cache took 4.88 s. The integrated execution
instead compresses each tile as it is built, avoiding two complete
caches. A separate streamed replay recomputed the primordial weights
from the input parameters. Its primary node array matched the
two-cache replay to $1.69\times10^{-17}$ relative Frobenius error.
Distance ratios spanned 0.99424 to 1.00361 with no fallback.

| Lensed spectrum | Maximum relative vector error in $D_\ell$ | Maximum absolute difference in $\mu\mathrm K^2$ |
| --- | ---: | ---: |
| TT | 2.21e-7 | 0.002451 |
| TE | 4.49e-7 | 6.68e-5 |
| EE | 1.46e-7 | 1.28e-5 |
| BB | 7.81e-8 | 8.48e-9 |

Here $D_\ell=\ell(\ell+1)C_\ell/(2\pi)$. The primary node file is
dimensionless and the lensed file uses thermodynamic microkelvin.
Maximum absolute log-score differences were 0.00028045 for full Plik
TTTEEE and 1.41e-7 for Commander TT. Raw SimAll EE scores and priors
were unchanged at these inputs. The new minus old total had mean
−0.00011070, RMS 0.00013027 and maximum absolute value 0.00028038.
This is a local numerical comparison. The additional projection
can change the target and the lowE table is discontinuous.

## Reproduction and scope

Use the [locked environment](../modax_pe/RUN.md) and
[positions file](../modax_pe/PRIMARY-REPLAY.md). Set the module search
path as in that runbook. Produce the captures once and repeat the
three replay commands independently. The score and stream checks
consume the recorded node file. All three verify the input digests.

~~~bash
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu MODAX_TARGET=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m modax_pe.source_store local
export PYTHONPATH="$PWD/local:$PYTHONPATH"
python -m modax_pe.time_inputs positions.npz capture --pairs 16
python -m modax_pe.time_replay capture replay --width 16
python -m modax_pe.time_replay capture replay --score "$DATA/baseline"
python -m modax_pe.time_replay capture replay --check-stream
~~~

The value-only option is `--time-panels` together with
`--common-grid --single-tables --fp32-source-products`. The run
metadata includes the time basis digest. The existing moving
fallback remains active when the absolute distance shift exceeds
0.06. Keep this opt-in until broader numerical and sampling checks
are available. No posterior result in the host replay uses this
approximation.

## Compare execution devices with the same score calculation

Use the same source overlay with the CUDA environment of
[the physical save comparison](../modax_pe/PHYSICAL-SAVES.md).
The optional final pass uses two fresh batches of 16 rows, ordered
exactly as in the CPU capture. It also calculates the moving low waves
and linear lensing potential on the execution device. The separate
postprocessor verifies the row identities, grid and hashes. It uses
one CPU implementation of the angular sum and Planck likelihood to
isolate differences upstream of that point. The final pass is
excluded from both sets of stage timings.

~~~bash
JAX_PLATFORMS=cuda,cpu MODAX_TARGET=cuda python -m modax_pe.source_batch \
  positions.npz physical-save-t4.json --groups 12 \
  --time-panels time-panels-t4.json --matched-nodes matched.npz
JAX_PLATFORMS=cpu MODAX_TARGET=cpu python -m modax_pe.time_matched \
  capture replay time-panels-t4.json matched.npz "$DATA/baseline" time-matched-t4.json
~~~

The primary difference within an allocation keeps the ODE output,
low waves and potential fixed. The cross-execution difference includes
changes in batch width and arithmetic on both host and device. Results
contain rows for both optical methods. A different lowE score is
reported even if the total score difference is small.
