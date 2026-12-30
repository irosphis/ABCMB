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

## Twelve moving projections on one Tesla T4

[Reduced results](blocks-t4.json) · [Isolated optical timings](angles-t4.json) ·
[Measured source](https://github.com/irosphis/ABCMB/tree/bd3c4ace665c37b42598f4479204774489cd17ff)

For this experiment replace the last argument above with **angles**.
The twelve-arm case rotates the order three times and reverses each
adjacent pair of batches. Each arm precedes every other arm three
times. The six batches use 48 physical positions and the same ABCMB
perturbation histories, moving distances and FP64 full-angle quadrature.
The three Planck components are evaluated separately after timing each
projection. The derivative arm supplies the spectrum and six columns.
We retain the precision distinction for the residual encodings described
above. The selected combined path uses ordinary FP64 coefficients.

| Layout | Value, seconds per 8 | Joint, seconds per 8 |
| --- | ---: | ---: |
| Packed baseline | 1.31591 | 5.19191 |
| Ordered coefficients | 1.07948 | 4.93207 |
| Spin support | 1.01950 | 4.75813 |
| Full panels | 1.42252 | 5.04176 |
| Residual 6 | 1.23196 | 4.93922 |
| Residual 4 | 1.05130 | 4.83377 |
| Ordered + angular response | 1.06774 | 3.62698 |
| Ordered + factored correlations | 1.05827 | 3.38740 |
| Ordered + separate factors | 1.00149 | 3.42024 |
| Ordered + fused angular map | 0.93066 | 2.94750 |
| Ordered + potential sweep | 0.98510 | 2.72730 |
| Ordered + both optical kernels | **0.84306** | **1.99808** |

These are medians of synchronized warm calls. The final row beat the
packed control on all six pairs, by 1.55–1.60 times for values and
2.57–2.72 times with columns. The packed control uses the original
automatic angular differentiation. Against the stronger ordered control
with response reuse the ratio of median joint times is 1.82.
The first calls with both kernels took 12.12 s and 39.72 s in a process
that had already compiled the preceding variants. The complete
twelve-arm worker including setup and checks took 1,540 s. The sampled
peak for this worker was 11,097 MiB, including other layouts.

The combined implementation keeps the [ordered radial evaluation](RECIPROCALS.md),
passes the density and tilt moments through [one time sweep](LIMBER-SWEEP.md),
then shares the [angular calculation](ANGULAR-BLOCKS.md) across physical
columns. Compared with the ordered response variant the separate
joint reductions are 0.679 s and 0.900 s. Their sum is close to the
observed 1.629 s reduction with both changes. The simpler radial
[spin optimization](SPIN.md) still has a measurable benefit without
either optical kernel. This experiment did not measure a spin plus
combined layout.

No SimAll bin score changed across any of the 12 algorithms. With both
optical kernels the largest absolute log-score change vs packed was
$2.93\times10^{-10}$ and the largest relative change to the scaled
smooth force was $3.07\times10^{-11}$. A separate CPU Cobaya/clipy
process rescored all 1,152 saved rows. The largest component difference
was $4.55\times10^{-12}$. This checks packing and contraction. The
same clipy implementation is used on both sides.

Use **--endpoint-sky ordered-combined** in the
[physical driver](../modax_pe/RUN.md). For split HMC this changes the
FP64 acceptance evaluator. Direct HMC uses the full joint projection at
every drift. The ratios above exclude recombination, evolution, score
evaluation, foreground updates and trajectory initialization.

Raw calls, replay inputs and checks are in two archive parts.

[Part 1 of 2](https://drive.google.com/file/d/1sU8N1rjLWBOXtrrCoqCiSwGgCptG0Htf/view) ·
[Part 2 of 2](https://drive.google.com/file/d/1BF5UAbv_1BCzuZ96teX0dWFc6AF2LFET/view)
