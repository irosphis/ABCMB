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
