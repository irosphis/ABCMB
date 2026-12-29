# Factoring the scalar source and lensing calculations

[Source algebra](channels.py) · [Lensing operators](lens_map.py) ·
[Tests](test_channels.py) · [Original moving projection](MOVING.md)

This path uses ABCMB's moving conformal distances, all source times,
the original transfer wavenumbers and the same physical equations.
It factors linear operations. The number of equations and all solver
tolerances stay fixed. No training data or fitted theory response
enters the calculation.

## Four coarse fields instead of ten fine fields

At one time let $M$ be the original matrix from ABCMB's sparse
Chebyshev nodes to the transfer grid. In the native calculation ten
perturbation fields go through this same matrix. At fixed time the
background coefficients are independent of $k$. The only remaining
powers of the query wavenumber can be applied after the multiplication.

Use $H=aH_{\rm phys}$, $g$ for visibility, $E$ for opacity attenuation,
primes for the derivatives in the existing ABCMB tables and $\dot H$
for the conformal derivative. Keep the four native scale factors $s_i$.
The fields on the coarse grid are

$$
\begin{aligned}
A &= s_{\rm SW}\,g(\delta_\gamma/4+H\alpha')
  +s_{\rm ISW}\{g(\eta-H\alpha'-2H\alpha)
  +2E(H\eta'-\dot H\alpha-H^2\alpha')\}\\
&\quad +s_{\rm Dop}H(g\alpha'+g'\alpha),\\
B &= s_{\rm Dop}H(g\theta_b'+g'\theta_b),\\
C &= s_{\rm ISW} E(H\alpha'+2H\alpha-\eta),\\
P &= g(2\sigma_\gamma+G_0+G_2)/8 .
\end{aligned}
$$

For a fine-grid query $q$ the four transfer sources become

$$
S_{T0}=MA+q^{-2}MB,\quad S_{T1}=q MC,\quad
S_{T2}=s_{\rm pol}MP,\quad S_E=\sqrt{6}\,MP.
$$

Moving $q^{-2}$ inside $M$ would change the Doppler contribution.
Keeping $P$ separate also preserves E polarization at zero temperature
polarization scale. The quadrature weight and $1/H$ are unchanged.

Each row of $M$ has support on a single KSet, with adjacent sets
sharing an endpoint. The implementation checks every omitted
coefficient for exact zero and multiplies five contiguous panels on
the current design. The 2,496 by 184 matrix has 459,264 entries, of
which 80,638 lie inside the five panels. The ten original dense
products cost 4,592,640 multiply-accumulates per time sample. The four
panel products cost 322,552. The **14.24-fold reduction** applies to
these matrix operations alone. The background, perturbations, radial
projection, lensing, score and sampler also consume time.

## Cache the map to knot slopes

The ABCMB linear-matter lensing path interpolates
$y_i=\delta_m(k_i)/k_i^2$ to a uniform grid in $\ln k$. Write $D$ for
the map to its 2,000 values and $S$ for the linear operator returning
not-a-knot cubic spline slopes. At evaluation time the program uses
$Dy$ and $(SD)y$. One construction of $SD$ replaces a tridiagonal
solve at every lensing time, cosmology and derivative direction. A
cubic Hermite polynomial still uses the moving query
$\ln[(\ell+1/2)/\chi]$. The high-wavenumber log-log extension continues
to use the native routine. A second fixed matrix maps the 130 angular
nodes to 3,761 multipoles before lensing. This method is restricted to
the tabulated sparse grid with linear matter power.

The host implementation was checked on two actual scalar histories
with four physical derivatives. The largest absolute differences in
weighted sources and their derivatives were 3.42e-15 and 3.45e-13.
Distances and their derivatives were unchanged. The maximum relative
Euclidean norm differences over lensing-potential multipoles were
2.01e-16 for the value and 2.72e-14 for the four columns. These local
algebra checks exclude projection timing. Discrete SimAll decisions
must still be checked after projection.

## Running the checks

Set the same Python paths as in the [backend setup](../modax_pe/README.md).

```bash
JAX_ENABLE_X64=true python -m pytest --import-mode=importlib "$HMC/projection/test_channels.py"
```

The optional factored pass of the [matched driver](../modax_pe/force_pairs.py)
uses the same moving mixed projection in all cases. The double-precision
fluid run times the four-field change alone and both changes together.
The single-precision run times both together. The projections retain
radial support and use the same angular correction as the mixed control.
[Analysis](../modax_pe/compare_linear.py) compares the warm stage timings,
spectra, component scores and gradients and requires identical solver
counters. Startup, cache storage and numerical limits are reported separately.
