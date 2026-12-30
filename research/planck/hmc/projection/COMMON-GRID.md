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
