# Improve the sparse acoustic spectra before lensing

[Static operator](multipoles.py) · [Value, JVP and transpose tests](test_multipoles.py) ·
[Optical derivative replay](multipole_force.py) ·
[Physical comparison](../modax_pe/common_endpoints.py) ·
[Likelihood attribution](../modax_pe/common_report.py)

## Why the sparse grid matters

The production grid calculates the primary transfer functions at
130 multipoles between 2 and 3770. The last 85 intervals are each
40 multipoles wide. The angular lensing calculation consumes 3,761
consecutive powers from 2 through 3762. A short stencil can visibly
flatten a peak or displace a TE crossing even when the perturbation
equations converge. For a resolved sinusoidal term with frequency
$\omega$, the interpolation remainder of degree $p$ on a regular
mesh of spacing $h$ scales locally as $(\omega h)^{p+1}$ in the
small-spacing limit. This estimate leaves out boundary effects,
nonuniform spacing and errors already in the samples.

Let $u_i$ be a transfer node and $e_i$ a unit vector on the node grid.
With $S_p$ the interpolating not-a-knot spline of degree $p$, form

$$
 M^{(p,w)}_{\ell i} = \frac{w(u_i)}{w(\ell)}
                       S_p[u,e_i](\ell),\qquad
 C^{\rm dense}_{\ell}=\sum_i M^{(p,w)}_{\ell i} C^{\rm sparse}_{u_i}.
$$

The control uses $p=3$ and $w=1$, as in ABCMB. The two candidates
use $p=5$ and either $w=1$ or $w(\ell)=\ell(\ell+1)$. The latter
interpolates $D_\ell$ internally and returns $C_\ell$. The two
factors of $2\pi$ cancel. The input map has exactly the same shape,
data type and matrix multiply in all cases. Weights are constructed
once on the host. Sampled values are preserved and extrapolation is
disallowed. The deflection spectrum retains its own original calculation.

For the existing fixed node grid, the Jacobian-vector product is
$M\,\delta C$ and the transpose action is $M^T\bar C$. A model with
parameter-dependent knots would also need derivatives of $M$. No
neural network, training set, CLASS-based correction or interpolation
of cosmological parameters is involved.

## Separate the error sources

1. **Raw power.** Choose eight positions by Hubble rank in the
   [768-state input](../modax_pe/WIDE-ENDPOINTS.md). Compute unlensed
   CLASS TT, TE and EE through 3770, using the tight CLASS settings
   with a maximum linear multipole step of five. Compare reconstructed
   power only at omitted nodes. CLASS has its own discretization error.
   Normalize TE with $\sqrt{C_\ell^{TT}C_\ell^{EE}}$. The independent
   raw check also includes degree seven as a boundary-stability diagnostic.
2. **Differentiation.** Start from the [two real ABCMB powers and six
   physical columns](RESPONSE.md), immediately before the angular map.
   The first 129 transfer nodes are present directly. Recover the final
   one at 3770 by solving the last cubic row at 3762. Reject a small
   coefficient or any failure to reproduce the entire original input.
   Transform all primary columns with the same operator. Retain the
   original potential and its tangents. Through full angular lensing
   and the smooth Planck score compare the six-column pullback to
   central differences at three step sizes along the supplied columns.
   The ODE is held fixed in this derivative test. SimAll is recorded
   separately and excluded from both derivative estimates.
3. **Physical likelihood.** For each group of sixteen retained positions,
   solve ABCMB in FP64 once. Reuse the entire history, background, transfer
   grid, Bessel functions, angular geometry and likelihood parameters.
   Pass three different constant matrices to the same compiled moving
   projection, in all six execution orders. Use the original SimAll
   table in every score. Compare every candidate to a separate tight
   CLASS evaluation at the same positions and estimate posterior shifts
   by paired importance weighting. The reference points remain draws
   from their original chain.

This experiment checks whether an error is reduced at fixed numbers
of modes, source times and sparse transfer nodes. A change of the
pre-lensing map changes the numerical target. It cannot be treated as
a bitwise-preserving performance improvement.

## Reproduce

Use `POSITIONS` from [the 16-chain replay](../modax_pe/WIDE-ENDPOINTS.md)
and `POWERS` from [the optical archive](RESPONSE.md). Run the first
command in the CLASS environment. Use the JAX CPU environment for
the two following commands. Keep the native FP64 CPU and GPU environments
separate as described in [the physical run guide](../modax_pe/RUN.md).

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CLIPY_NOJAX=1 \
    python "$HMC/reference/raw_multipoles.py" "$POSITIONS" raw
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
python -m reference.check_multipoles "$POSITIONS" raw raw-multipoles.json
python -m projection.multipole_force "$POWERS" "$DATA" force
~~~

In the CUDA environment, use the following suite. Save telemetry
to `out/gpu_samples.csv`. Run the report in a separate JAX CPU process
using the original ABCMB and [paired CLASS records](../reference/PHYSICAL-PAIRS.md).

~~~bash
JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=true \
    bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" common "$POSITIONS" \
    --method combined --multipoles
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.common_report \
    out "$BASE/paired" "$TIGHT/tight" comparison.json --bands-data "$DATA"
~~~

## Optical derivative result on the CPU

[Measured pullbacks and secants](multipole-force-host.json)

The recovered sparse spectra and six sets of tangent columns reproduce
the input dense field within $1.92\times10^{-17}$ of each field's
own peak absolute magnitude. The table gives the worse of the two
position-wise relative Euclidean residuals in six scaled coordinates.
The step size multiplies the six physical scales in the record.

| Primary variable | 0.08 | 0.02 | 0.005 | Relative force change from cubic at the two positions |
| --- | ---: | ---: | ---: | ---: |
| Quintic Cl | 1.79e-5 | 1.77e-6 | 2.02e-7 | 2.87%, 6.76% |
| Quintic Dl | 1.79e-5 | 1.75e-6 | 2.06e-7 | 2.92%, 6.87% |

For quintic Cl, the full log likelihood changes by −0.197 and −0.335.
For quintic Dl the corresponding changes are −0.200 and −0.341.
Neither position changed its SimAll score. A separate Cobaya/clipy
process verified all six skies to within 4.33e-12 per component.
This is an interface check against the same likelihood library.
The sizable change in the smooth force makes it important to test
the posterior across many positions. An improvement cannot be inferred
from these two values alone.

## Optional physical sampling

The [driver](../modax_pe/RUN.md) accepts `--primary-spline quintic`
or `--primary-spline weighted` for a combined, grouped or offset moving FP64
sky. Omit this argument for the original cubic interpolation.
In a direct trajectory the physical spectrum and all derivatives
use the new operator. For a split sampler, only the acceptance
evaluator changes. A frozen pilot remains fixed. The altered target
is explicit in the plot caption and in the analysis, with a copy
of the operator and its checksum bound to the checkpoint. Reject
continuation under a changed operator. Keep the draws from different
interpolations separate.

## Unlensed CLASS check

[Eight points, exact node list, settings and channel errors](raw-multipoles.json)

CLASS 3.4.4 supplied dense unlensed power at eight positions from
the original 768. These runs took a total of 1,099.56 s in a
single-threaded worker sharing the CPU with other reference runs.
The measured range 2 through 2508 contains 98 knots and 2,409
omitted multipoles. The last three numerical columns below are RMS
errors in $D_\ell$ in square microkelvin, pooled over the eight
positions and those omitted multipoles only. The row norm is the
largest sum of absolute coefficients on the entire input grid
through 3762. It bounds amplification of an absolute perturbation
of the supplied $C_\ell$ values in the infinity norm.

| Degree | Variable | Row norm | TT | TE | EE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | Cl | 1.979 | 0.232523 | 0.033005 | 0.006015 |
| 3 | Dl | 1.935 | 0.256357 | 0.034722 | 0.006205 |
| 5 | Cl | 4.666 | 0.024965 | 0.002360 | 0.000432 |
| 5 | Dl | 4.465 | 0.027823 | 0.002510 | 0.000388 |
| 7 | Cl | 13.870 | 0.027134 | 0.002655 | 0.000434 |
| 7 | Dl | 12.836 | 0.026597 | 0.002525 | 0.000406 |

The fifth-degree Cl map cuts these three RMS errors by factors
of 9.31, 13.98 and 13.93 compared with native cubic interpolation.
The Dl version has the smallest EE residual. Raising the degree
from five to seven increases the worst amplification bound by
almost a factor of three for both variables, with little benefit
to the measured RMS. The two fifth-degree maps advance to the
physical comparison. The raw reconstruction test alone cannot
determine which one gives better cosmological parameter estimates.

## Matched physical comparison on one T4

[Measured values](multipoles-t4.json) · [Figure](https://drive.google.com/file/d/1usWBzYSBtQsEFBmQyeqrLuPCrPw1mCCj/view) ·
[Figure code](multipole_impact.py) · [CLASS resolution](../reference/PHYSICAL-PAIRS.md)

On 768 retained 27-parameter positions, changing the interpolation
matrix reduced the centered RMS difference from tight CLASS by **30%**.
The transfer functions, 130 sparse multipoles, full angular calculation
and three separate Planck likelihoods were otherwise unchanged. Each
group of 16 positions shared its FP64 perturbation solve across the
three interpolation tests. No physical history was shared between
distinct positions. The revision was `37ef53a`.

| Interpolation | Warm projection + Planck, s | Centered RMS | Max absolute difference | SimAll changes vs CLASS |
| --- | ---: | ---: | ---: | ---: |
| Cubic Cl | 1.76379 | 0.16376 | 0.68292 | 675 |
| Quintic Cl | 1.76322 | 0.11390 | 0.42242 | 675 |
| Quintic Dl | 1.76305 | 0.11399 | 0.42868 | 673 |

The times average 42 warm groups in balanced order. The median
paired cubic/quintic Cl time ratio was 0.99997. The perturbation
calculation added 0.943 s per group. Worker wall time was 805 s
including startup and all three projections. Sampled board peak was
5,051 MiB. A separate CPU Cobaya/clipy process verified 2,304 saved
inputs with maximum component error below 5.46e-12.

The following entries are the tight CLASS mean minus the indicated
ABCMB mean, in posterior SD, with paired Monte Carlo errors. Each
column reweights the same original positions. The Kish fractions
relative to equal weights were 0.989 for quintic Cl and 0.974 for
tight CLASS. They do not account for chain autocorrelation.

| Parameter | Cubic Cl | Quintic Cl | Quintic Dl |
| --- | ---: | ---: | ---: |
| Baryon density | −0.02463 ± 0.00566 | −0.00272 ± 0.00427 | −0.00372 ± 0.00428 |
| Cold matter density | +0.05347 ± 0.00571 | +0.00113 ± 0.00420 | +0.00206 ± 0.00421 |
| H0 | −0.06581 ± 0.00591 | −0.00452 ± 0.00428 | −0.00532 ± 0.00429 |
| Optical depth | −0.00513 ± 0.00583 | −0.01664 ± 0.00397 | −0.01624 ± 0.00398 |
| Log amplitude | +0.01848 ± 0.00629 | −0.00433 ± 0.00416 | −0.00371 ± 0.00416 |
| Scalar tilt | −0.05056 ± 0.00609 | −0.00692 ± 0.00426 | −0.00750 ± 0.00427 |

The $H_0$ correction from moving to quintic Cl alone is −0.06129 SD.
It accounts for most of the earlier difference on these inputs.
Five cosmological shifts shrink. The exception is optical depth.
For its remaining −0.01664 SD shift, the additive band attribution is
−0.01383 from TE, −0.00549 from TT, +0.00051 from EE, +0.00069 from
Commander and +0.00148 from SimAll. Removing the discrete lowE term
would change the posterior and would leave the leading TE contribution.
The decomposition concerns the likelihood response and does not
identify which physical model or numerical method causes the residual.

Use the quintic Cl option for the next sampling comparison. It improved
the separate reconstruction check and the physical comparison at no
measurable cost here. The tiny Cl versus Dl difference in total RMS
does not establish a general preference. The original cubic remains
the default. Never concatenate posterior draws across these targets.

Rebuild the figure from the projection directory with

```bash
python multipole_impact.py raw-multipoles.json multipoles-t4.json impact
```

Owner archives with the matched inputs, execution record and numerical checks

[Part 1 of 3](https://drive.google.com/file/d/1HCgLWnhzw-p-oV5yLxNCjg7469BOLV3d/view) ·
[Part 2 of 3](https://drive.google.com/file/d/1JAyXGyrtA5sVeTnaksfGIWeIanJlG2Hj/view) ·
[Part 3 of 3](https://drive.google.com/file/d/1X7aWiReaAD40pG_e6tC2fk5VIsVq4wr9/view)
