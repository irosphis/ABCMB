# Retaining the moving sky in double precision

[Coefficient construction](debye_pair.py) · [CUDA evaluator](debye_pair.cu) ·
[Host measurements](debye-pair-host.json) · [Live driver](../modax_pe/tail_work.py)

The moving-grid operator needs both $j_\ell(x)$ and $j_{\ell+1}(x)$
at $x=k\chi$ to form temperature, polarization and their derivatives.
The original analytic tail evaluates square roots, inverse trigonometric
functions and oscillatory phases twice per point. Its cost is paid
again for every input distance. The [local ODE option](OPTICS.md)
uses a recurrence to propagate from a nearby knot. Here we instead
tabulate the analytic tail itself.

For each interval $[4i,4i+4)$ and each adjacent order, sample the
original Debye expression at 19 Chebyshev roots and convert to the
power basis in $t=x/2-(2i+1)$. Use a double-precision Horner evaluation
for the two polynomials with interleaved coefficients. For example,

$$
  j_\ell'=\ell j_\ell/x-j_{\ell+1},\qquad
  Q_\ell=\frac{(3\ell(\ell-1)-2x^2)j_\ell+6xj_{\ell+1}}{2x^2}.
$$

The native transition branches, adjacent-order derivative identities,
moving distances and full lensing angular grid remain in use. This
option applies above the original transition and below $x=8192$.
The original large-argument expression handles the rest. The derivative
uses ABCMB's radial identities. It is not the literal derivative of the
piecewise polynomial fit. Both quantities require numerical checks.

## Measured error

The table for the physical 130 multipoles contains 80,936,960 bytes.
A host sweep evaluated 35 abscissae per qualifying segment including
edges, with 15,260,884 order evaluations. Maximum absolute difference
from the FP64 Debye expression was $1.20\times 10^{-15}$. Multiplying
the residual by $x$ gave maxima of $4.41\times10^{-12}$ against the
FP64 expression and $9.78\times10^{-15}$ against the extended host
expression. The four columns in the table audit contain absolute
and $x$-scaled residuals for both references in this order.

Two physical histories from the [reduced early system](../modax_pe/EARLY.md)
were replayed through the FP64 host version of the radial kernel. Relative
to direct evaluation, the largest temperature $D_\ell$ change was
$8.19\times10^{-10}$ microkelvin squared. The largest relative L2
discrepancy of a $D_\ell$ derivative was $5.98\times10^{-12}$.
The complete Planck log likelihood changed by at most $1.51\times10^{-11}$
and the scaled smooth force by $1.18\times10^{-11}$ in relative norm.
These checks isolate projection error at fixed histories. They do not
assess truncation of the physical model. The replay uses values of the
original SimAll table for the full likelihood.

The one- and five-column SM75 programs compiled with NVRTC to 35,192
and 38,776 bytes. Compilation alone does not establish a throughput
benefit. The live comparison rotates all six orders of native,
[factored](CHANNELS.md) and factored with the paired table, reusing the
same physical histories within each group. Use `--paired-debye` in
the double-precision pipeline, or `--local-radial paired64` for an
individual moving-grid evaluation. The default path is unchanged.

## Coalescing loads across neighboring wavenumbers

Each radial thread integrates one wave, one multipole and one cosmology.
Consecutive threads of a warp visit consecutive wavenumbers. At a fixed
time they often need the same or neighboring polynomial segments.
The original layout stores the two orders together with 19 degrees
in succession, making the stride between segments 304 bytes. The
optional [packed evaluator](debye_pair.cu) transposes the segment
and degree dimensions **inside** 32-segment tiles. One aligned
16-byte load fetches the two orders. With segment number $s$ and
degree $n$, the address in pairs relative to the current multipole is

$$
 i=32(19\lfloor s/32\rfloor+n)+(s\bmod 32).
$$

The polynomial, Horner order, transition tests and time integration are
unchanged. The 80,936,960 byte table is rearranged once. The runtime
checks 16-byte alignment. The estimator below counts distinct 32-byte
sectors within one warp for one degree and time. It excludes cache
hits across instructions, all non-polynomial branches and all other
data. It measures address locality, not DRAM traffic.

* Two physical skies gave 204,971,327 qualifying points across
  6,461,842 nonempty warp iterations. Compute $s=\lfloor k\chi/4\rfloor$
  wherever the paired branch applies. Summing distinct $s$ per warp
  gives 116,940,010 original sectors. Summing distinct
  $\lfloor s/2\rfloor$ gives 61,700,767 sectors with tiles, 52.76% as many.
* The host C++ replay ran both entire radial kernels on 499 integration
  cells, 2,496 waves and 130 multipoles. All 1,297,920 temperature
  and polarization transfer entries matched bit for bit in FP64.
* NVRTC 13.3 targeting SM75 emitted 79 versus 60 static global load
  instructions for the value kernel and 99 versus 80 for the joint
  kernel. Registers stayed at 68 and 96 respectively. Neither build
  reported spill loads or stores. These are offline compiler results.
* The [FP64 comparison](../modax_pe/DOUBLE.md) times the plain and
  packed tables on the same histories and exports both spectra.
  The sampling target stays fixed independently of that result.
