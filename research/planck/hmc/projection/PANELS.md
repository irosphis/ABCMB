# Separate precision for the residual of a moving radial function

[CUDA kernel](panels.cu) · [Packed words](panels.py) ·
[Host replay](panel_replay.py) · [Residual bound](panel_audit.py) ·
[Device driver](../modax_pe/tail_work.py)

## Where the work is

A radial thread needs the adjacent orders $j_\ell(x)$ and $j_{\ell+1}(x)$
at the **same** moving argument $x=k\chi$. In the oscillatory region the
[packed control](DEBYE.md) reads 19 pairs of coefficients per query.
At each time and wave the segment is independent of multipole, so in
principle one could combine times within a segment by forming a number
of source moments. On the two physical grids most segments contain too
few samples. Even a hypothetical reduction to four operations per
occupied width-four segment, retaining the direct sum in sparse
segments, would eliminate only about 6% of point evaluations on the
first grid. That estimate excludes the cost of constructing the moments.

The alternative here keeps all 499 time cells and all wave and angular
nodes. On the same analytic part of each original Debye function,
construct a degree-11 polynomial in each unit interval. As in the
[crossing-aware layout](RECIPROCALS.md), apply the original three
threshold tests separately. Keep the original table near the turning
region and the analytic high-argument fallback at and beyond 8192.
For $s=\lfloor x\rfloor$ and $t=2x-2s-1$ write

$$
 P(t)=\sum_{j=0}^{m-1}a_jt^j+
       t^m \sum_{r=0}^{11-m}a_{m+r}t^r,\qquad |t|\le 1 .
$$

The two Horner chains are independent. A pure FP64 implementation uses
$m=6$. The other two methods store and evaluate the **second** chain
in FP32. The phase, interval selection, leading chain, $t^m$, final
combination, angular factors, analytic distance response and accumulators
stay in FP64. One aligned 16-byte load contains a pair of FP64 numbers
for the leading terms or four FP32 numbers for the residual. Mixed arrays
cross the XLA boundary as opaque unsigned 64-bit words.

| Method | FP64 degrees | FP32 degrees | Bytes per oscillatory order pair per query | Table MiB |
| --- | --- | --- | ---: | ---: |
| Packed control | 0–18 | none | 304 | 77.19 |
| blocks | 0–11 | none | 192 | 195.00 |
| residual6 | 0–5 | 6–11 | 144 | 146.25 |
| residual4 | 0–3 | 4–11 | 128 | 130.00 |

Unit intervals make the total table larger despite fewer bytes per
lookup. Cache reuse, branch divergence and occupancy determine the
hardware cost. The mixed cases are diagnostics. Neither is available
as an FP64 sampling endpoint.

## Rounding and physical replay

With FP32 unit roundoff $u=2^{-24}$ define $\gamma_n=nu/(1-nu)$.
For the coefficient of $t^r$ in the second chain allow one conversion,
$r$ uses of the rounded argument, $r$ multiplications and at most $r+1$
additions. The individual error against the exact polynomial of the
stored FP64 coefficients is bounded by
$\gamma_{3r+2}|a_{m+r}|$ for $|t|\le 1$, up to the additive underflow
guard in the program. The argument errors can be correlated. The
bound counts them all. It excludes polynomial approximation and
roundoff in the leading terms, final FP64 arithmetic, spectra and
likelihood. The [envelope](panel-envelope.json) over 2,129,920
segment-order pairs is below $8.98\,10^{-14}$ for residual6 and
$1.14\,10^{-11}$ for residual4, in the raw radial functions.

The host [comparison](panel-host.json) uses the full CUDA source as
ordinary C++ for two ABCMB histories. There are 1,297,920 transfer
entries. The last three columns below are maximum changes in unlensed
$D_\ell$ in square microkelvin at the 130 nodes, with a common test
power law $A_s=2.1\,10^{-9}$, $n_s=0.965$ at $0.05$ per Mpc.

| Against packed | Transfer relative L2 | TT | EE | TE |
| --- | ---: | ---: | ---: | ---: |
| blocks | 2.14e-15 | 1.82e-12 | 1.43e-14 | 5.69e-14 |
| residual6 | 1.35e-13 | 4.88e-11 | 1.47e-14 | 1.67e-13 |
| residual4 | 2.04e-11 | 1.09e-8 | 4.12e-12 | 6.98e-11 |

## Reproduce

Use the [two numerical inputs](https://drive.google.com/file/d/1_1LdyzLTSAu9Cv6PGr50Yukbi9wMG8h7/view)
with SHA-256 `64d221859cd618a0b2be1040460d899a46cf8b965bafc8a913396079361a5178`.
The host replay needs a C++ compiler and pytest. The CUDA job uses
the [moving projection environment](RECIPROCALS.md). The packed, ordered and [spin](SPIN.md) controls
share exactly one coefficient buffer. The [previous six-way measurement](RECIPROCALS.md)
includes the short unit-width FP64 layout with degree 12. The current comparison uses six groups of
eight real Planck positions, matching primal and tangent histories,
all lensed spectra and original lowE. Each layout takes each launch
rank once for both the value and joint calls.

~~~bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m projection.panel_audit ABCMB-radial-input.npz bound.json
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m projection.panel_replay ABCMB-radial-input.npz replay.json
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" pipeline "$POSITIONS" \
    2 0 6 double off off off blocks
~~~
