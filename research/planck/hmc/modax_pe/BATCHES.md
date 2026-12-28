# Physical Planck batches on a T4

[Protocol and memory layout](WIDE.md) · [Measurements](batches.json) ·
[Two-chain trajectories](SCANS.md) · [Earlier memory failures](WIDTHS.md)

At 32 distinct cosmologies modax evolved the perturbations **3.88
times as fast** as the cooperative CUDA backend. Throughput through
the Planck score improved by **25%**. At eight cosmologies including
the smooth derivatives, throughput through the full computation improved
by **53%**. The limiting operation changed from evolution to projection
and scoring. A 16-row modax gradient could not allocate its scratch
space in this sequence of calls.

The [pinned tree](https://github.com/irosphis/ABCMB/tree/993e030d804b6b62aa079a0da6eee09cd4c9f2ab/research/planck/hmc/modax_pe)
ran without a working patch. Both processes used the same Tesla T4
with 15,360 MiB, driver 580.82.07, BFC on demand, double precision,
the [locked packages](cu13.txt) and the ABCMB conformal clock.
The modax 0.9.0 control used the isolated 0.03 [step limit](step_limit.py),
compact coefficients, one direction per thread, the exact late
state reduction and a phase scan. CUDA used aligned events and
register factors with the same step ceiling. Both used the same full
FP64 lensed projector, Plik TTTEEE, Commander TT, raw SimAll EE and
priors. Lensing reconstruction was off.

Every mode of every cosmology in a batch went into one compiled
evolution call with 200 modes per row. The input producer and the
projection each processed successive pairs. This distinction matters
when interpreting the speedup. The run contains 32 unique cosmologies
from the [posterior fixture](ENSEMBLE.md), reused at smaller sizes,
in the derivative test and across methods. There are no sampling
transitions in these timings.

## Wall time

All times are synchronized seconds per batch. First is the first call
at that shape, including any compilation in that call. Calls ran in
table order within a process, so later entries could reuse earlier
work. Initial model setup took 121.08 s on CUDA and 104.19 s on
modax, outside these columns. Each remaining time column is the
median of three warm calls. Stage medians need not sum to the median
total. The final stage includes mode validation, spectral projection,
scoring and the derivative contraction when enabled. Board memory is
the largest 250 ms sample over the first and warm calls for that size.
It includes any pool retained from earlier calls.

### Log posterior in physical coordinates

| Method | Batch | First | Host and inputs | Evolution | Sky and score | Total | Rows/s | Board MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA | 8 | 111.02 | 0.958 | 1.719 | 3.565 | 6.247 | 1.281 | 4545 |
| modax | 8 | 369.88 | 0.958 | 0.752 | 3.543 | 5.259 | 1.521 | 5115 |
| CUDA | 16 | 13.58 | 1.913 | 3.530 | 7.129 | 12.585 | 1.271 | 4545 |
| modax | 16 | 17.20 | 1.901 | 1.099 | 7.127 | 10.139 | 1.578 | 5125 |
| CUDA | 32 | 26.21 | 3.761 | 6.893 | 14.231 | 24.885 | 1.286 | 4547 |
| modax | 32 | 26.48 | 3.844 | 1.774 | 14.238 | 19.885 | 1.609 | 5131 |

At 32 rows the projection and score took 14.24 s for modax. That is
roughly 72% of the median total. The evolution used only 1.77 s.
Eliminating all evolution work would save less than a tenth of the
warm total at this point. Increasing the number of modes in flight cannot
scale throughput proportionally when other operations run in pairs.

### Log posterior with 27 smooth derivatives

| Method | Batch | First | Host and inputs | Evolution | Sky and score | Total | Rows/s | Board MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA | 8 | 238.55 | 2.652 | 14.074 | 8.150 | 24.909 | 0.321 | 8651 |
| modax | 8 | 640.15 | 2.689 | 5.586 | 8.049 | 16.309 | 0.491 | 10293 |
| CUDA | 16 | 51.22 | 6.698 | 28.003 | 16.294 | 51.046 | 0.313 | 8651 |
| modax | 16 | — | — | — | — | — | — | — |

Each derivative computation covers the four evolving physical
directions and two primordial directions. The score includes all 21
sampled nuisance coordinates. The force excludes the discrete SimAll
term. At eight rows the first modax call with derivatives took 401.60 s
longer than the corresponding CUDA call. Warm calls saved 8.60 s
each. Roughly 47 further calls at this shape would absorb the initial
difference under this particular benchmark. This estimate excludes the
preceding forward controls, separate setup and any HMC overhead.

## Memory and allocation failures

The earlier reduced eight-row program needed 5.381 GB of XLA temporary
storage. [Restoring the frozen fields after merging directions](WIDE.md)
reduced this to 3,050,573,176 bytes in this run. The eight-row call
completed all four projections and all three warm repeats. The JAX
process peaks at that point were about 5,447 MiB for modax and
5,217 MiB for CUDA. Board peaks were larger.

For 16 rows the compiled modax call required 433,763,840 bytes of
arguments, 1,600,204,824 bytes of results and 6,114,300,024 bytes of
temporaries. It failed to allocate the 5.69 GiB temporary buffer.
The model, projection buffers, other retained allocations and library
workspaces also occupy memory. These measurements do not determine
the absolute capacity of the device. CUDA completed all sizes and
exited 0. The modax process exited 1 and the suite exited 4.
No time or posterior value is assigned to that failed call. The
earlier platform allocator dispatch failure and the subsequent host
counter check are documented [separately](WIDE.md).

## Numerical checks

* Within each backend the first eight rows had identical total scores
  across all successful forward batch sizes. CUDA also reproduced the
  eight gradients in the 16-row call. Switching from a forward solve
  to its joint evaluation changed the total log likelihood by at most
  $1.33\times 10^{-9}$ for CUDA and $1.40\times 10^{-10}$ for modax.
* Over the 32 forward rows the median and maximum absolute differences
  in total log likelihood were 0.00150 and 0.00552. No raw SimAll
  score changed above $10^{-9}$. Maximum absolute differences in
  $D_\ell$ were 0.00632, 0.0000424, $8.31\times 10^{-8}$ and 0.00145
  in $\mu\mathrm{K}^2$ for TT, EE, BB and TE. The TE statistic remains
  finite across zero crossings.
* For the eight common gradient rows the median and largest relative
  changes in the scaled six-dimensional force norm were 0.000420
  and 0.00483. We compute $\|D(g_m-g_c)\|_2/\|Dg_c\|_2$ with the input
  scales in the measurement file. The largest absolute scaled nuisance
  change was 0.000522. These are differences between two numerical
  solvers. Neither serves as an exact derivative reference.
* A separate CPU Cobaya process rescored 144 saved rows using the
  NumPy clipy path. Maximum absolute errors were below $5.69\times
  10^{-12}$ for Plik, $5.69\times 10^{-14}$ for each low multipole term
  and $5.33\times 10^{-15}$ for the prior after accounting for the
  constant normalization. This checks the adapter with the supplied
  spectra. Both processes use clipy.

For throughput-sensitive jobs evaluate the projection and foreground
work together with the solver. For small jobs include compilation.
Keep the cooperative path available for lower startup cost and for
gradient batches that exceed the measured modax memory budget.
