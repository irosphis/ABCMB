# Factoring the radial reciprocals on the moving grid

[Packed table](DEBYE.md) · [Inner loop](radial.cu) · [Host tests](test_inverse_radial.py) · [Paired measurement](../modax_pe/tail_work.py)

For positive wavenumber $k$ and comoving distance $\chi$ the radial
functions use the same argument $x=k\chi$ at every multipole.
Keep this product in FP64 for the phase, branch and table address.
Precompute $1/\chi$ for each batch and source time, and $1/k$ per
wave thread. Form $r=(1/k)(1/\chi)$ at each visited cell. Write the
oscillatory radial functions as

$$
 b=(\ell r)j_\ell-j_{\ell+1},\quad
 c=\left(\frac32\ell(\ell-1)r^2-1\right)j_\ell+3rj_{\ell+1},\quad
 e=N_\ell r^2j_\ell.
$$

The analytic tangent also consumes $r$. The $k\,\mathrm d\chi$ factor
still uses each original distance tangent. The tabulated near-turning
region, analytic high-argument fallback, number of source cells, order
of summation, polynomial degree and angular quadrature are unchanged.
The reassociation can change FP64 rounding.

* `packed` is the [existing control](DEBYE.md).
* `inverse` factors the divisions in one loop.
* `ordered` uses the same arithmetic in three successive loops. On a
  descending distance grid it visits the high-argument fallback, local
  polynomial and turning region in that order. The first failing cell
  in a region becomes the first candidate for the next one.

These options are available via `--endpoint-sky` on the research
drivers. They reject invalid wave and distance grids with nonfinite
output. No change to the default. The host replay of the radial kernel
for two cosmologies, 130 multipoles, 2496 waves and 499 times gave
a maximum absolute transfer change of $3.47\times10^{-18}$ and an
L2 error relative to packed of $1.29\times10^{-17}$. The two reciprocal
variants agreed bitwise. A separate host test covers one, two and five
columns around the analytical and table boundaries, including $x=8192$.

The SM75 compiler reported 68, 70 and 74 registers per thread for the
three value kernels, and 96, 124 and 126 with four tangents. No local
spills were reported. Extra register pressure can offset arithmetic
savings. The following standalone mode reuses each of six groups of
eight physical histories, rotating all six orders of the three complete
FP64 projections. It skips the shared sky to limit live workspaces.
Keep the pipeline positions from the [DISCO comparison](../modax_pe/DISCO.md).

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" pipeline "$POSITIONS" \
  2 0 6 double off off off reciprocals
```

On the CPU, run `python -m modax_pe.radial_report out comparison.json`.
The three algorithms operate on the same histories within each
eight-row group. A separate [staged probe](../modax_pe/radial_parts.py)
uses only the first pair per group. It separates source formation,
radial evaluation, primary spectra, Limber integration and angular
correlation with a synchronization at each boundary. This probe
can materialize extra intermediates. Use the complete eight-row
call to decide between algorithms and the two-row probe to identify
which individual operations are worth changing.

## Sharing the oscillatory branch across channel thresholds

The three native tabulated channels change to their asymptotic formula
at different arguments. For thresholds $b_0,b_1,b_2$ the packed kernel
tabulates the adjacent Debye pair for $x\geq\max_i b_i$. In between
the thresholds it can still evaluate both analytic oscillatory phases.
One such cell makes other threads in the warp wait. On one physical
499-time grid, 0.106% of cells lay in this interval. In groups of
32 adjacent wavenumbers, 1.24% of groups contained such a cell.

The new variants start the two polynomials at the segment containing
$\min_i b_i$. The analytic expansion is defined throughout this segment.
Setup verifies that the segment begins above both turning points.
Evaluate the pair once. Each channel below its individual threshold
still uses its own cubic table. Recompute the polarization radial using
the selected monopole. The original analytic branch handles arguments
from 8192 onward. All products, sums and coefficients remain in FP64.

A second change trades less per-cell arithmetic for a larger,
higher-resolution coefficient table. Narrower segments vary less over
the local coordinate, so fewer Horner terms suffice. The table below
uses the host translation of the CUDA kernel for the same two physical
source histories as the packed reference. These are transfer residuals.

| Layout | Width | Degree | Segments per tile | Table MiB | Max absolute change | Relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| crossing | 4 | 18 | 32 | 77.19 | 5.56e-17 | 1.11e-16 |
| medium | 2 | 14 | 32 | 121.88 | 2.40e-16 | 2.61e-15 |
| short | 1 | 12 | 1 | 211.25 | 2.02e-16 | 2.37e-15 |

All three SM75 builds used 68 registers per primal thread and 96 per
five-column thread. The compiler reported zero spill loads and stores.
These figures exclude pressure from the rest of the projection.
On the GPU, replace the final word `reciprocals` with `layouts` in the
command above for a six-way comparison. Each layout occupies each
launch rank once. The original three-way command still works.

## Six full-angle projections on a Tesla T4

[Measured arrays](radial-t4.json) · [Complete numerical archive](https://drive.google.com/file/d/1GPYfgDgzRpJvekmsKwGg8w9Zf4TKXzGB/view)
· [Measured source revision](https://github.com/irosphis/ABCMB/commit/cc735256f52e1a102369d5125d77a8f084b0f83a)

Each measurement uses the same full FP64 physical histories across
six layouts. Six batches of eight give 48 distinct positions. Rotate
the order so each kernel occupies every rank once, then compare the
timings within each batch. A joint call uses the four perturbation
derivatives and also returns the two primordial columns. The times
below are synchronized medians in seconds for eight positions, from
history to lensed spectra. They exclude integration and scoring.

| Implementation | Value | Joint | Median paired value speedup | Max change in value log likelihood |
| --- | ---: | ---: | ---: | ---: |
| packed | 1.33849 | 5.19448 | 1.000 | 0 |
| inverse | 1.18376 | 4.95631 | 1.132 | 3.86e-11 |
| ordered | 1.08039 | 4.92652 | 1.239 | 3.86e-11 |
| crossing | 1.18284 | 4.97866 | 1.132 | 4.57e-11 |
| medium | 1.31617 | 5.02669 | 1.019 | 9.77e-11 |
| short | 1.59425 | 5.17169 | 0.840 | 1.23e-10 |

The ordered version won every matched comparison against packed.
The six ratios were 1.227–1.239 for values and 1.047–1.058 for the
joint calculation. The reciprocal factorization supplies the first
part of the gain. Using the monotonicity of the moving argument for
loop boundaries gives a further median factor of 1.094 over inverse
for values. Reducing the degree by increasing the table to 211 MiB
made value evaluation slower. The measurement does not separate
cache misses from instruction scheduling.

In a separate synchronized stage profile of each batch's first pair,
the radial kernel fell from 0.24070 to 0.16777 seconds. Source
construction, power integration, lensing potential and angular
correlation took 0.00738, 0.00058, 0.02590 and 0.06969 seconds
respectively. These separate calls introduce extra synchronization.
The primary difference is inside the radial operator.

For ordered, the maximum relative change in spectral derivative norm
was 5.89e-16 or less. The corresponding maximum change in the scaled
smooth physical score was below 4.67e-12. The original SimAll values
agreed for all six layouts in both calls. A separate Cobaya/clipy CPU
worker verified the three likelihood terms and prior for 576 saved
rows. The largest absolute component error was below 4.78e-12.
Both interfaces use clipy.

The first ordered value and joint calls including compilation took
12.56 and 38.10 seconds, after the same control had loaded shared
code. Setup of the common FP64 coefficient table took 5.33 seconds.
Peak board use during this comparison was 11,067 MiB with multiple
layouts resident. Total pipeline time was 1,547.6 seconds including
the physical preparations. The measured projection gain alone does
not determine sampling throughput.
