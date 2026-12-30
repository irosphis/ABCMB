# One Wigner launch for independent cosmologies

[Batching rule](angular_batch.py) · [CUDA grid](angular_batch.cu) ·
[Checked FFI](angular_batch.cc) · [Host replay](test_angular_batch.py) ·
[Original angular operator](ANGULAR-BLOCKS.md)

The fused angular implementation calls one scalar FFI from a JAX
vectorization. The original FFI requests sequential batching. Each
sky therefore reads the 12 Wigner families in a separate launch.
There is ample parallel work in a single sky. The open question is
whether scheduling the same angles of adjacent skies together can
reduce repeat reads or dispatch overhead.

## Grid

Keep the exact same FP64 `piece` for the four correlation sums, the
24-multipole span, the analytic shear and variance partials and the
subsequent angular inversion. Only the launch layout changes. A custom
batching rule passes two unbatched buffers for the common geometry and
two batched buffers for powers and angle coefficients. One launch
returns all partial sums. The original JAX derivative rule for the
primal and the explicit six-column calculation remain available.

A block index identifies a group of $f$ cosmologies, one multipole
interval and one angular tile. Its threads select the angle and one
cosmology. For sky $b$ and tile $t$, the Wigner table index is $t$
and the angle and output tile index is $b N_{\rm tiles}+t$. The angle
coefficients remain specific to each sky. There are two schedules.

* With $f=1$ adjacent blocks request the same geometry. Their execution
  order and cache residency depend on the hardware scheduler.
* With $f=2$ two rows share a block. Each warp still reads consecutive
  angles. An unmatched row in an odd batch contributes no threads.

The kernel makes no additional copies of the Wigner table. Partial
sums from multiple skies are live together and can increase temporary
storage. A single custom call in the lowered program cannot establish
a reduction in elapsed time.

## Validation and use

The CPU test compiles the same CUDA offset function and inner sum as
C++, comparing with independent single-row launches. It checks odd
populations, independent angle coefficients, partial spans, both grid
layouts and the JIT of a complete lensing calculation. An instrumented
callback checks that a three-sky JAX vectorization passes only one
geometry and makes one grouped call. CUDA 13 NVRTC for SM75 reports
72 registers for the primal kernel and 254 for the seven-column kernel,
with no spills. The corresponding single-sky launch uses 72 and 251.

The existing moving projector accepts an injected launcher. To bind
pairs, use the following when building the optical map. The common
geometry and the lensing potential calculation do not change.

~~~python
from functools import partial
from projection import angular_batch, moving_angles
project = moving_angles.build(
    ss, "combined", dual, launcher=partial(angular_batch.launcher, fold=2)
)
~~~

Use the same [physical powers](ANGULAR-BLOCKS.md) and environment as
the original experiment. This option measures both grouped layouts
against the existing fused CUDA primal and explicit-column control.
The 36 synchronized rounds rotate and reverse the three execution
orders before reporting paired medians. The unit is one pair of
cosmologies. The worker does not run thermal evolution or HMC.

~~~bash
JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m projection.angular_bench physical.npz out/angles --count 36 --cuda --batch-skies
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true \
  python -m projection.angle_scores out/angles "$DATA" scored
~~~

## Physical pair on a Tesla T4

[Measured arrays](angular-batch-t4.json) ·
[Evaluated revision](https://github.com/irosphis/ABCMB/tree/8353acb8be8982fd7c44d82c74e64113ae61a45a) ·
[Owner archive](https://drive.google.com/file/d/1j81DaiIVqH_sA5uMZV0nznGKWoiboWzE/view)

The unit is **two physical skies**. Each entry is the median of 36 warm,
synchronized measurements on the same two rows. Ratios are medians of
within-round ratios. XLA temporary storage is a static executable estimate.
Peak device use over all arms was 4,225 MiB.

| Layout | Values ms | Ratio | Values + six columns ms | Ratio | Joint temporary bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| One launch per sky | 38.158 | 1.000 | 70.644 | 1.000 | 526,657,608 |
| One launch, adjacent blocks | 37.918 | 1.008 | 63.063 | 1.119 | 351,105,608 |
| One launch, two rows per block | 37.560 | 1.012 | 62.966 | 1.121 | 351,105,608 |

The joint calculation saves 7.68 ms per pair and one third of the estimated
temporary storage. Both grouped layouts perform similarly. These timings
support eliminating the sequential FFI batch. They do not identify a
measurable benefit from sharing one block in particular. A change of
roughly 1% in the value-only path has little practical significance here.

Both grouped layouts reproduced the control spectra and all six derivative
columns exactly on these inputs. The subsequent Planck likelihood and
smooth forces agreed exactly. The maximum absolute difference from the
independent CPU wrapper across twelve component-score vectors was below
`3e-12`. Both wrappers use clipy. This comparison tests integration and
does not establish independent validation of the likelihood code.

For an opt-in end-to-end run select `--endpoint-sky ordered-grouped`.
It keeps the ordered moving radial projection and compact Limber sweep,
selecting the two-row launch in place of the per-sky angular launch.
`ordered-combined` remains available as the direct control. During live
HMC the same choice applies at the initial state and every drift. The
table above excludes all other stages of those evaluations.

Owner archive SHA-256
`a87e74b72fd4b3cbbc4d2a257b8b651d294d6b7edf066ef2050a2a89749332c6`.
