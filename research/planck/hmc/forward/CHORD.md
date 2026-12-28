# One primal factorization per step on a Tesla T4

[Measurements](chord.json) · [Driver](combined.py) · [CLASS and Planck protocol](COMBINED.md) · [Four-source experiments](../operator/FEEDBACK.md)

**ABCMB forward time fell from 14.122 to 7.036 seconds per pair.**
This is a measured 2.01-fold throughput improvement. DISCO took
0.07888 s on the same T4, leaving a factor of 89.2. The ten-point
check against CLASS favors ABCMB at these settings. Equal accuracy
and posterior throughput have not been established.

![Synchronized pair timings and full Planck differences](chord.png)

## Keep the forward and differentiated algorithms separate

The [previous experiment](COMBINED.md) factored all five distinct
implicit stage matrices even in a forward call. That saves repeated
work when derivatives need those matrices, and adds expense when
only a primal trajectory is requested. This experiment keeps one
frozen chord preconditioner per step and six updates per implicit
stage. It combines the CPU background, GPU perturbations and a
reusable radial projection. The one-factor path retains the
original Kvaerno5 controller, grid and tolerances.

All methods evaluate the same two cosmologies per batch. Each total
is the mean of four synchronized warm pairs. The labels FP64 and FP32
refer only to the Schur linear algebra. The physical RHS, evolution
state, controller, lensing and output stay in FP64. Both cached
methods use the six-part FP32 radial table. The native projection
times come from projecting the same histories a second time, then
adding that duration to the corresponding background and evolution
times. Each combination includes a single projection.

| Solver | Background incl. transfers | Perturbations | Projection and lensing | Seconds per pair | Points/s |
|---|---:|---:|---:|---:|---:|
| ABCMB GPU control | 3.401 | 7.793 | 2.929 | 14.122 | 0.142 |
| CPU background, FP64, native | 0.241 | 7.762 | 2.937 | 10.940 | 0.183 |
| CPU background, FP32, native | 0.268 | 6.387 | 2.934 | 9.590 | 0.209 |
| CPU background, FP64, cache | 0.241 | 7.762 | 0.381 | 8.384 | 0.239 |
| CPU background, FP32, cache | 0.268 | 6.387 | 0.380 | 7.036 | 0.284 |
| DISCO | Included in ODE | 0.0625 | 0.00883 | 0.07888 fused | 25.354 |

The fastest ABCMB warm pairs took 7.116, 7.100, 6.951 and 6.974 s.
DISCO fused times were 113.7, 86.3, 57.1 and 58.3 ms. DISCO's split
times were measured separately. Its fused and split spectra matched.
The mean of the four fused calls is retained despite the spread.

Background placement saved 3.13 s, perturbations 1.41 s and projection
2.55 s relative to the GPU control in this session. The step from the
FP64 cache row to the FP32 cache row saved 1.35 s overall. Compared
with the split DISCO timings, 94.7% of the remaining absolute gap is
before projection. Even a zero-cost perturbation solve would leave
0.648 s in background and projection, 8.2 times the entire DISCO
fused call. Accelerating only one block cannot reach that target.

### Startup and storage

The driver ran on a 15,360 MiB Tesla T4, driver 580.82.07, using
JAX 0.8.1 for ABCMB and JAX 0.10.2 for the separate DISCO process.
ABCMB model setup took 116.75 s. The first control, FP64 cache and
FP32 cache pairs took 281.21, 251.90 and 215.81 s, respectively,
including compilation. The later variants reuse compiled stages.
The first table build took another 7.49 s for 2,470.6 MiB and was
amortized over both variants. ABCMB's cumulative JAX allocator peak
was 3,191.2 MiB. The highest one-second device memory sample during
ABCMB forward execution was 4,335 MiB, and the highest sample across
the session was 8,587 MiB. The session including the separate matrix
benchmark consumed 0.62 Colab compute units. DISCO grid setup took 376.21 s and its first fused
pair took 9.45 s. All times exclude environment installation. These
timings contain no gradients, likelihood calls or sampler steps.

## Numerical impact

We used the [ten-point protocol and CLASS grids](COMBINED.md).
The same physical input vectors and ABCMB reionization redshifts
were verified for the two GPU programs and the independent CPU
reference. CLASS output was reused after checking those inputs.
The Planck 2018 score includes full Plik TTTEEE, Commander TT and
original SimAll EE with the same 21 nuisance values per point.
Lensing of the spectra is on. The additional lensing reconstruction
likelihood is off.

| Difference | Max absolute Δ log L | Centered RMS | RMS Plik distance | Changed SimAll values |
|---|---:|---:|---:|---:|
| FP64 cache vs GPU control | 0.001598 | 0.000654 | 0.000576 | 0 |
| FP32 cache vs GPU control | 0.001565 | 0.000573 | 0.000497 | 0 |
| FP32 vs FP64, both cached | 0.000521 | 0.000155 | 0.000272 | 0 |
| FP32 cache vs FP32 native | 0.001595 | 0.000579 | 0.000496 | 0 |
| ABCMB GPU control vs tight CLASS | 0.490775 | 0.266884 | 0.410953 | 8 |
| FP32 cache vs tight CLASS | 0.490437 | 0.266763 | 0.410997 | 8 |
| DISCO vs tight CLASS | 1.559210 | 0.661867 | 0.784692 | 10 |
| Refined CLASS vs tight CLASS | 0.048394 | 0.022454 | 0.029378 | 2 |

Relative to the control the fastest variant changed Plik by at most
0.001931 and Commander by 0.000366. Maximum absolute TE difference
in $D_\ell$ was 0.000465 microkelvin squared. The maximum absolute
differences normalized to the control were 1.53e-5 for TT, 3.43e-6
for EE and 8.73e-6 for TE, with TE normalized to the geometric mean
of the two auto spectra. The local solver change is small compared
with the difference to CLASS. This sample cannot establish a bound
on posterior shifts or guarantee lowE stays in the same bins elsewhere.

The [existing BlackJAX pilot](../projection/INTERIOR.md) uses shared
FP64 implicit stages and true native endpoints. Its 49.67 s per
two-chain round is a different measurement. We have not replaced
that path or extrapolated an HMC speedup from the forward result.

## Reproduction

Use the [combined protocol](COMBINED.md#reproduction) on a fresh T4
with [revision 339d99a](https://github.com/irosphis/ABCMB/commit/339d99a2e88cf82aa3b1b0c5b935d8db8ca0b819)
for the GPU commands. Use the current branch for analysis. Replace
the default forward command and output filenames as follows, keeping
the DISCO and CLASS commands and their environments unchanged.

```sh
JAX_PLATFORMS=cuda,cpu python hmc/forward/combined.py out/abcmb --chord
JAX_PLATFORMS=cpu python hmc/forward/summarize_combined.py out --data data --output hmc/forward/chord.json
python hmc/forward/plot_combined.py --chord
```

For a single forward variant the following excerpt uses the same
components and omits benchmark controls. Start from the physical
six-column rows used by the [driver](combined.py). Build the table
once and reuse it across batches of the same shape. Change the
Schur arithmetic to `"fp64"` to select the other cached row.

```python
import jax
import jax.numpy as jnp
from boltzmann import host_background, prepare, stages
from projection.lensed import projector

# rows is a (2, 6) FP64 array of physical cosmological parameters.
model = prepare(rows, grid="sparse", implicit_jvp="cyclic", linear_precision="fp32",
                indexed_saves=True, compact_history=True, row_major=True)
_, (bg, evolve, native) = stages(model)
background = host_background(bg, jax.devices("gpu")[0])
build, project = projector(model.SS, parts=6)


def forward(batch, cache=None):
    z, _, _ = background(batch, False)
    pt, _ = evolve(z, None)
    if cache is None:
        cache = build(z, pt, jnp.float32)
    cube, _ = project(cache, z, None, None, pt, None)
    return cube, cache
```
