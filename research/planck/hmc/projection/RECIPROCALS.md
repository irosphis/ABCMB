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
