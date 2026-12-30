# One primary interpolation contract across physical endpoints

[Matrix and checkpoint](primary_spline.py) · [Grid](../projection/common_grid.py) ·
[Held-out inputs](endpoint_batch.py) · [GPU replay](primary_replay.py) ·
[Paired analysis](primary_report.py) · [First 768 positions](../projection/MULTIPOLES.md)

## Computation

A trajectory can now use the same sparse-to-dense interpolation
operator with either the native moving integrals or the shared radial
quadrature. The 130 input powers and 3,761 primary multipoles still
use FP64. The interpolation choice is independent of the precision of
each perturbation regime and of the radial tables. On a common grid,
the physical and fallback projections take the same optics argument.
The recorded array digest and interpolation label must agree with both
the checkpoint and the saved matrix. A missing alternative label, a
changed angular method or a mismatched spline fails analysis.

For a batch with a given ionization history and perturbation solve,
each angular variant consumes the same transfer history. Each
cosmology keeps its own history. The architecture in
[`build_many`](../projection/common_grid.py) binds several compact
angular operators to one radial table and one set of lensing moments.
A single compiled projection takes either interpolation matrix as data.
The angular recurrence has its own executable and reads the same table.
This avoids building, converting and retaining extra device copies
of the radial blocks when isolating an angular change.

## Independent comparison design

Use the 32-chain [moving-grid run](ROUND-PIPELINE.md), separate from
the 16 chains used to select the quintic matrix. The 36 retained
rounds start at 97, end at 377 and have stride eight. Each round is
split into two disjoint groups of 16 for the device. Reassemble both
groups before computing importance weights and Monte Carlo errors.

| Output | Perturbation regimes | Radial integration | Primary power | Angular sum |
| --- | --- | --- | --- | --- |
| moving | DDD | moving FP64 | cubic Cl | combined |
| quintic | DDD | moving FP64 | quintic Cl | combined |
| early64 | DSS | shared FP32 products | quintic Cl | combined |
| single | SSS | shared FP32 products | cubic Cl | combined |
| corrected | SSS | shared FP32 products | quintic Cl | combined |
| offset | SSS | shared FP32 products | quintic Cl | grouped offset |
| batch | SSS | shared FP32 products | quintic Cl | full batch, same offset |

D and S indicate double and single precision inside the adaptive ODE
kernel. The outer states and times are double. The three regimes are
the pre-fluid, fluid and streaming systems. Each group uses three
physical solves for the seven layouts. The thermal callback is shared
by all seven. The angular operators consume all original multipoles.
The three ODE calls cycle through all six permutations. The four SSS
layouts rotate the order (0, 1, 3, 2) modulo four so each ordered
adjacent pair occurs once per cycle. The last 60 groups cover five
complete cycles of both schedules after skipping the first 12. Every saved position contributes to
precision comparisons. A history that would require the moving-grid
fallback stops this isolated comparison. Physical chains support the
fallback and count such transitions.

## Separate the two lensing widths

The Limber integral uses each perturbation history and its associated
matter spline. Only the resulting potential spectrum and the unlensed
powers enter the Wigner transforms. The previous implementation kept
both stages inside the pair loop. Each pair read the same tables for
the deflection moments, correlations and inverse transforms.

The [batch path](../projection/moving_angles.py) runs only the potential
integral in the pair loop. It then applies the deflection maps and
inverse transforms to the whole population as matrix products. For a
fixed Wigner family, deflection $P$ and correlation $X$ these have the
form

$$
 Z_{ba}=\sum_{\ell}P_{b\ell}D_{\ell a}, \qquad
 C_{b\ell}=\sum_a w_a X_{ba}D_{\ell a}.
$$

The middle correlation kernel also receives all rows in one launch.
Its damping and coefficients still belong to one sky at a time. Only
geometry is shared. Compare the two offset layouts on identical
sources. This trade-off increases the number of simultaneously live
angular partial sums while limiting the transient matter spline to
two cosmologies. The [host test](../projection/test_moving_angles.py)
counts launch widths and compares spectra including lensing.

## Commands

From the [solver environment](RUN.md), use the original 32-chain
paired directory and the matching tight CLASS companion.

```bash
python -c 'import sys
from pathlib import Path
from modax_pe.endpoint_batch import collect
collect(Path(sys.argv[1]), Path(sys.argv[2]), population=True)' "$PAIRED" replay.npz

bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" regimes replay.npz --primary-replay

JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.primary_report \
    out "$PAIRED" "$TIGHT" comparison.json --bands-data "$DATA"
```

Use the separate CPU reference environment for Cobaya and rescore
each of the seven output prefixes with `reference.verify_saved`.
`reference.npz` contains the fixed distances and weights only.

In a production trial add `--primary-spline quintic` to the
[phase-specific endpoint](PRECISION-CHAINS.md) and select
`--endpoint-sky ordered-combined` or `--endpoint-sky ordered-offset`.
The angular route, precision and spline each have their own recorded
configuration. All such trials require separate posterior summaries.

## Optional DISCO value comparison

Use [the additional two pins](disco-cu13.txt) in the same environment.
Append `--save-midpoint` to the regimes command, then run the following
command on the same allocation before the CPU report.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" disco-values out/regimes
```

The first process retains the physical reionization midpoint of each
row after the HyRex solve. A second process loads the unmodified modax
library, DISCO-EB and DISCO-CMB. It substitutes that midpoint only in
the input to the [DISCO model](../forward/disco_reference.py). The
actual Planck likelihood and prior still receive the original 27 columns.
Rescore `out/disco/value_*.npz` in addition to the seven ABCMB prefixes.
The report checks the row order, midpoints, priors, GPU model and the
two non-overlapping telemetry intervals. Saving midpoints makes the
DISCO companion mandatory in the report.

The timed boundary is the sum of the synchronized evolution and
projection-with-score stages. It omits the ABCMB CPU solver and the
cost of producing the supplied midpoint. DISCO has its own radiation
approximation, recombination model, time, wave and projection grids.
Its evolution includes constructing its own model and sources. ABCMB
returns a history and builds sources during projection. The sum is
more comparable than either stage alone. This is a matched conditional
forward test. A speed ratio here does not estimate posterior throughput.
The importance-weight overlap and residuals against tight CLASS describe
the particular configurations tested and the retained region only.

## Reuse the full angular batch in a chain

For a separate trial, use `--endpoint-sky ordered-offset-batch`
with `--common-grid` in the physical response command. The operator
combines the angular powers for all rows in the current endpoint
batch. It does not join foreground moves or independent chains'
acceptance tests. A row outside the supported radial range retains
the original pairwise moving projection with the same offset
recurrence. The checkpoint identifies the exact shared operator.
A different angular layout must start a new run, since floating-point
order can affect discrete likelihood decisions.

## T4 result on 1,152 retained positions

[Measured values and errors](accuracy-t4.json) · [Evaluated source](https://github.com/irosphis/ABCMB/tree/cfad5a01cfd22b61e24c7041a978a21ec21ef9c8) ·
[Figure in PDF](https://drive.google.com/file/d/1oVNKQ0y7zwE6pCTfu8sTCd-8H02FGFh5/view) · [Figure in PNG](https://drive.google.com/file/d/1cLKbO2Qz1Ocj_pAHy9C7j-TXJW28FKTf/view) ·
[Paired primary chains](PRIMARY-CHAINS.md)

The population-wide Wigner transform reduced mean projection and
scoring time by **22.2%** relative to the same offset recurrence
in pairs. It won in all 60 warm groups. The paired median speed
ratio was 1.285 and the 10th and 90th percentiles were 1.269 and
1.300. The maximum change in a spectrum was 4.55e−13 square microkelvin.
The centered RMS of the change in log likelihood was 4.38e−11.
No SimAll scores changed between the two layouts.

### Device seconds per 16 rows

| Mode | Evolution | Projection and score | Sum | Sum / DISCO | Centered RMS to CLASS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moving cubic | 0.9682 | 1.8800 | 2.8482 | 18.08 | 0.16668 |
| Moving quintic | 0.9682 | 1.8802 | 2.8484 | 18.09 | 0.10871 |
| Shared DSS quintic | 0.6846 | 0.5733 | 1.2579 | 7.99 | 0.10937 |
| Shared SSS cubic | 0.3293 | 0.5758 | 0.9051 | 5.75 | 0.15059 |
| Shared SSS quintic | 0.3293 | 0.5741 | 0.9034 | 5.74 | 0.09093 |
| Shared SSS quintic, offset | 0.3293 | 0.5271 | 0.8564 | 5.44 | 0.09093 |
| Shared SSS quintic, batch | 0.3293 | 0.4102 | 0.7395 | 4.70 | 0.09093 |
| Conditional DISCO | 0.1106 | 0.0469 | 0.1575 | 1.00 | 0.88839 |

The RMS column uses the standard deviation of the total log likelihood
difference on the original positions, after removing a constant.
Plik accounted for most of the variation. Its component SD was 0.0907
for batch and 0.8888 for conditional DISCO. The CPU Cobaya process
recomputed Plik, Commander, SimAll and priors for 9,216 vectors.
All component differences were below 5.92e−12. The two wrappers
share clipy. The tight CLASS comparison uses a separate theory solve
for each of the 1,152 positions with the same physical inputs.

Of the remaining 0.5820 s gap per group, 0.2187 s lies in evolution
and 0.3633 s in projection with score. The stage boundary
places the construction of sources on different sides. ABCMB carries 25 fields from the perturbation
solution and reconstructs sources in projection. DISCO saves line-of-sight
sources during the solve. ABCMB uses 200 modes and 500 saves, followed
by 2,496 transfer modes and 130 primary multipoles. DISCO uses 164
modes, 600 saves, 2,664 transfer modes and 125 primary multipoles.
The physical grids, closures and angular methods differ. These data
do not identify the cost or error of a single approximation across
the two solvers. The separate [gradient study](INTEGRATED.md) used
an earlier ABCMB projection and groups of eight.

The sampled whole-board peaks were 9,229 MiB during the seven ABCMB
layouts and 13,871 MiB during the DISCO process. The ABCMB process
took 1,435.4 s including compilation and output. The DISCO process
took 492.8 s including 419.9 s of reference grid setup. These processes
perform different amounts of work. The first batch cost for the
SSS evolution was 224.0 s, with another 24.7 s at the first batch
projection. The corresponding DISCO calls cost 5.61 s and 28.37 s.
Initialization and executable reuse differ across methods.
The median CPU thermal preparation was 0.784 s per group, already
longer than the fastest ABCMB device sum. Overlap matters when
translating device times into production rates.

### Residuals at the same positions

Entries give the tight CLASS mean minus each reweighted mean, in
standard deviations of the original population. Errors use the paired
influence series with the original chain axes. The reference here has
tighter settings than the independently sampled CLASS chain.

| Parameter | Moving quintic | SSS batch | Conditional DISCO |
| --- | ---: | ---: | ---: |
| Baryon density | −0.0058 ± 0.0030 | −0.0027 ± 0.0025 | −0.1163 ± 0.0265 |
| Cold matter density | +0.0036 ± 0.0035 | +0.0102 ± 0.0030 | +0.0012 ± 0.0262 |
| H0 | −0.0077 ± 0.0035 | −0.0102 ± 0.0030 | −0.0868 ± 0.0261 |
| Optical depth | −0.0109 ± 0.0033 | −0.0110 ± 0.0028 | +0.0096 ± 0.0272 |
| Log amplitude | −0.0020 ± 0.0032 | −0.0012 ± 0.0027 | −0.0187 ± 0.0262 |
| Scalar index | −0.0092 ± 0.0034 | −0.0118 ± 0.0029 | −0.1743 ± 0.0291 |

The relative Kish weight ESS was 98.8%, 98.5% and 47.1%, respectively.
These measure overlap with the input sample. DISCO's lower overlap
limits the precision of the reweighting estimate. It has no independent
Markov chain in this comparison. Some residuals on the new ABCMB path
are individually resolved. A smaller RMS at lower precision can also
reflect cancellation with other discretization errors. Precision and
angular effects should be read separately.

For TE the maximum absolute band-power differences were 0.05975
and 0.26499 square microkelvin for batch and DISCO. The maximum
relative errors using the geometric mean of TT and EE were 0.00537
and 0.00245. The RMS relative errors were 0.000281 and 0.000741.
The more favorable RMS does not imply smaller errors at every multipole.

### Rebuild the figure

After running the commands above, let `commit.txt` contain the exact
GPU revision and `cobaya.json` the independent rescoring output.
Use the CPU environment and [record builder](primary_record.py).

~~~bash
python -m modax_pe.primary_record comparison.json cobaya.json \
    out/regimes/summary.json commit.txt accuracy-t4.json
python -m modax_pe.primary_figure accuracy-t4.json ABCMB-conditional
~~~

The owner's archive contains the eight spectrum sets, timings,
independent scoring records and the frozen physical input rows.

[Part 1 of 8](https://drive.google.com/file/d/1CYxlwODeY6lJjDZ0Csctz0G4xQ1GE8MO/view) ·
[Part 2 of 8](https://drive.google.com/file/d/14VuNYT3j8DYCXhPVlDwhob4jpbLBuYx9/view) ·
[Part 3 of 8](https://drive.google.com/file/d/1BZD7-HWQ2McFvD7ER7gekgeC99exJ57D/view) ·
[Part 4 of 8](https://drive.google.com/file/d/1FQzrDxtZHsh9ayrq46jAJw3PGH2zpN6S/view) ·
[Part 5 of 8](https://drive.google.com/file/d/13odoZ670H3HLB6PzzXQAcGoCXP4NW6Bg/view) ·
[Part 6 of 8](https://drive.google.com/file/d/11U0Ff1fo7LchPBepSkMCb0uz9e90bUJ0/view) ·
[Part 7 of 8](https://drive.google.com/file/d/1XQuyt0Sqis5xHjfhhsjXFTBZ-pKAkgTJ/view) ·
[Part 8 of 8](https://drive.google.com/file/d/1pFhMy5m59zmEAO2QR226iKQKPALJZA_E/view)
