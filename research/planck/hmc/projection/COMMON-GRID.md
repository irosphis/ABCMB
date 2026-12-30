# A common radial grid for independent physical backgrounds

[Radial contraction](common_grid.py) · [Measurement worker](../modax_pe/common_endpoints.py) ·
[Paired posterior analysis](../modax_pe/common_report.py) · [CPU tests](test_common_grid.py)

A physical acceptance calculation with 16 rows can launch the perturbation
evolution once. The ordered projection still evaluates several hundred
radial functions at every distance and wave for each cosmology. Even when
the sources are smooth, the radial functions oscillate. Recomputing them
in every lane limits the benefit of batching.

## Operator and numerical target

For a fixed fiducial grid $\bar\chi$, define $s_b=\chi_{b,0}/\bar\chi_0$
at the first source time. The high-frequency part uses $k_b=\bar k/s_b$
and $\chi_b=s_b\bar\chi$. The argument $k_b\chi_b$ is shared and
$d\ln k_b=d\ln\bar k$. This makes a matrix product possible at
each wave. With $a$ indexing the three temperature channels,

$$
 T_{b\ell}(\bar k/s_b)
  =\sum_{ja} R_{\ell a}(\bar k\bar\chi_j)
    s_b\bar w_j S_{ba}(\bar k/s_b,s_b\bar\chi_j).
$$

One matrix has rows indexed by multipole and columns by channel and
source time. The right hand sides are the different cosmologies.
The polarization source uses the spin normalization and a second
product with the monopole table. The operator keeps the independently
interpolated quadrupole. This avoids an extra approximation from
reconstructing it via a Bessel identity.

The coordinate transformation is exact for the continuum integral with
transformed bounds. The finite grid differs from the original. The
[shared interpolation](README.md) applies six-point time and wave
stencils. At long wavelengths the [original moving projection](long_waves.py)
is retained for the first 128 waves. The two contributions meet through
complementary quintic windows evaluated at the physical wave number.
Power integration uses full-grid trapezoid weights before [tiling](WAVE-SUM.md).

The angular map now consumes the three integrated node spectra directly.
It uses the actual history and background for the potential, all 3,833
Wigner nodes and all input multipoles. Splitting these two stages lets the
radial contraction use 16 columns while the lensing workspace only holds
two cosmologies. The FP32 control rounds the three radial tables and the
two radial matrix products. Their inputs and outputs are otherwise formed
in FP64. The angular geometry and likelihood stay in FP64.

The reference cosmology is fixed before evaluating the 768 states.
This is a separate experimental quadrature. The sampling presets retain
the moving-grid acceptance target. An out-of-range distance ratio
($|s_b-1|>0.06$) produces an invalid result and stops the measurement.
It never clips a proposed cosmology to the table domain.

## Measurement design

Use the [wide endpoint inputs](../modax_pe/WIDE-ENDPOINTS.md), with the
same step ceiling of 0.03 as the production acceptance calculation.
One evolution and one set of thermal histories serve all optical calls
at each position. The order rotates through every permutation. The six
initial groups are excluded from the steady-state comparison. Elapsed
time includes synchronization of spectra and all Planck components.
An optional FP32 control requires a second copy of the table.

~~~bash
export XLA_CLIENT_MEM_FRACTION=0.90
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" common "$POSITIONS" \
  --width 16 --method combined --single-tables
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.common_report \
  out "$BASE/paired" "$TIGHT/tight" comparison.json --bands-data "$DATA"
~~~

The report checks the original chain identifiers, archived inputs, priors,
adaptive counters and launch order. It gives the error in TT, EE, BB and
TE, changes in SimAll, paired posterior shifts and the residual against
the higher-resolution CLASS calculation. The TE relative scale is
$\sqrt{C_\ell^{TT}C_\ell^{EE}}$, including near a TE zero.

## T4 result on 768 matched Planck positions

[Comparison and errors](common-t4.json) · [Measured revision](https://github.com/irosphis/ABCMB/tree/0797653a4ff5787051ca651124c3c3d11b2f3e8a) ·
[HMC support and fallback rule](../modax_pe/COMMON-VALUE.md)

Each batch contains sixteen cosmologies. The ODE and the physical
backgrounds are identical for all three projections. We ran the
[combined angular map](PANELS.md) in pairs. The figures are seconds
per sixteen positions, averaged over the last 42 groups. They include
the linear lensed spectra, Plik TTTEEE, Commander TT, the original
SimAll table and priors. They exclude the CPU producer, sampling and
archive writes. The median CPU production time over the same groups
was 0.788 s, overlapped with the previous device batch.

| Integration and radial arithmetic | Sky and score | With evolution | Paired sky speed range |
| --- | ---: | ---: | ---: |
| Moving FP64 | 1.91031 | 2.89155 | 1 |
| Shared FP64 | 1.04411 | 2.02536 | 1.80–1.87 |
| Shared FP32 tables and products | 0.58074 | 1.56199 | 3.25–3.35 |

The two changes have different effects. A common grid reduces repeated
radial work across the sixteen independent models. Narrowing only its
tables and products saves another 0.463 s. Evolution still costs 0.981 s,
or 63% of the last row. Across all 48 groups the three projections shared 79,862,595
ODE attempts, including 2,799,446 rejected attempts. The speed ratio for
evolution plus sky is 1.43 for FP64 and 1.85 with FP32 tables.

The master table occupies 3,117,975,552 bytes. Its FP32 copy occupies
1,558,987,776 bytes. The three-arm process retained both copies. It
peaked at 14,189 MiB of sampled board memory. Building the common grid
took 50.25 s, plus 8.90 s for the fiducial input and 0.48 s for casting.
The initial evolution call cost 262.25 s. The first moving, common,
and reduced-table projections took 30.06, 36.47 and 25.03 s respectively.
The entire measurement process took 838.17 s.

### Separating quadrature and arithmetic errors

In the table below a shift is a reweighted change of posterior mean
in units of one posterior standard deviation, using the same frozen
states. Uncertainties describe these paired changes. The last column
picks the largest absolute change among the six cosmological means,
with its sign retained. This test covers the sampled region.

| Change | Centered log likelihood RMS | Max absolute | SimAll score changes | Largest shift |
| --- | ---: | ---: | ---: | --- |
| Moving to common FP64 | 0.004038 | 0.03667 | 3 | $\omega_c$ −0.001472 ± 0.000296 |
| Common FP64 to FP32 products | 0.0000572 | 0.000168 | 0 | $\omega_b$ +0.0000179 ± 0.0000020 |
| Moving to common FP32 | 0.004040 | 0.03670 | 3 | $\omega_c$ −0.001477 ± 0.000296 |
| Moving to tight CLASS | 0.16376 | 0.68292 | 675 | $h$ −0.06581 ± 0.00591 |

The grid choice dominates the arithmetic change. The two common
evaluators returned the same SimAll values on all 768 positions.
Both differ from the moving evaluator on three positions. These jumps
come from the input spectra crossing cells in the original table.
The largest absolute changes in $D_\ell$ from moving FP64 to common
FP32 were 0.290, 0.00108, 0.00000242 and 0.00988 square microkelvin for
TT, EE, BB and TE. The maximum TE change relative to the geometric
mean of TT and EE was $1.13\times10^{-4}$. A CPU Cobaya/clipy process
rescored all 2,304 skies with a maximum component error of
$5.01\times10^{-12}$.

These results justify running the alternatives as explicitly labeled
discretizations. A Metropolis step that uses the common score targets
that discretization. Its draws must stay separate from the moving
control. The larger resolved discrepancy against tight CLASS remains.

Saved input positions, spectra, checks and commands are in two archive parts.

[Part 1 of 2](https://drive.google.com/file/d/17WDfHv1sxoDvwZg8iarmr3-eNsRajX6H/view) ·
[Part 2 of 2](https://drive.google.com/file/d/1WuAu6izQsg3yQDmPsICR6G53dubaDWBP/view)

## Reduce storage while constructing the table

The original comparison needs the complete FP64 and FP32 versions at
the same time. The inference worker only consumes one of them. In the
compact configuration, constructing the full FP64 cache followed by
a cast of every tile kept both versions alive during setup.

The streamed constructor evaluates the **same** FP64 Bessel code and
uses a separate JAX cast after the tile is ready. It waits for that
conversion and releases the FP64 reference before requesting the next
tile. Time and wave coordinates, the integration measure, temperature
and polarization sources, drift equations and angular lensing are
unchanged. The original explicit two-table calculation is still available
in the common-endpoint comparison.

If $B$ is the total FP64 table size and $b$ the largest FP64 wave tile,
the live storage required by the completed and in-flight table arrays
drops from $B+B/2$ to at most $B/2+b$. On the 13-tile physical grid
$B=3{,}117{,}975{,}552$ and $b=298{,}920{,}960$ bytes. The two bounds
are 4,676,963,328 and 1,857,908,736 bytes. Kernel scratch, the histories,
other arrays and allocator reservations are outside these bounds.

[CPU tests](test_common_grid.py) use real tabulated radial functions
with two and three families. A weak reference checks the release of
each master object and a bitwise comparison checks the stored values
against a post-cast of the full double cache. An object lifetime test
cannot establish physical GPU memory use. For that, record the device
allocator counters and sampled process footprint separately.

## Memory on matched 32-round prefixes

[Measurement](tile-storage-t4.json) ·
[Verifier](../modax_pe/table_lifetime.py) ·
[Isolated table replay](table_replay.py) ·
[Owner data](https://drive.google.com/file/d/1T4QwOHOSXG38s_HZoCBKXQXhM7JWWnrI/view)

The original 384-round compact run and a 32-round comparison used
the same Tesla T4 model and FP64 ODE, compact radial grid, weights,
32 starts, metric, random inputs and frozen derivative bank. We
compared just the first four blocks of eight rounds in both. The
generated evolution images have identical SHA-256 digests. The
archive includes both prefix traces and the code to compare them.

| Quantity | Full master | Cast per tile |
| --- | ---: | ---: |
| Sampled device high water mark (MiB) | 14,211 | 9,239 |
| JAX allocated peak (MiB) | 6,189 | 6,013 |
| Live JAX memory after block four (MiB) | 3,255 | 3,559 |
| Grid preparation (s) | 58.24 | 57.36 |
| Median seconds per round in blocks 2–4 | 3.427 | 3.459 |

The large reduction is in reserved device memory. Live allocation
after four blocks increased and the warm times are close. These are
separate T4 allocations with different executable revisions, so the
figures characterize the builds. They do not isolate the effect
of any one instruction.

All 1,024 primary and 1,024 foreground decisions agreed. We found
differences in 120 of 173 saved arrays. Already at the common initial
points the maximum absolute difference in a spectrum entry was
9.81e-6 square microkelvin. The maximum absolute change in an orbit
log ratio was 0.00275 and two trial lowE values changed after the
states had separated. Matching decision masks therefore do not imply
identical trajectories. The [same-process check](table_replay.py)
reconstructs only the two tables, with the original fiducial distances,
under a single JAX runtime. That test excludes the downstream matrix
products, thermal histories, perturbation evolution and HMC.

### Table identity in a single GPU process

The [paired T4 measurement](attenuation-t4.json) ran both constructors
at revision `6479a0e` in the same process. The FP64 build followed by a
cast and the blockwise build with immediate casting had **zero bit
differences** across 389,746,944 FP32 entries. The SHA-256 digest for
both buffers was
`4fb91181e667b89b06bf823bc8ef4f5ea3e326a5f7249f117b554495b337696b`.
This excludes mismatched table values in the isolated replay. It leaves
the origin of the earlier full-trajectory differences unresolved.
Allocation order, compiled reductions and downstream calculations
were outside this test.
