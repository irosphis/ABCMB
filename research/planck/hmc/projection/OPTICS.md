# Moving radial integrals and the lensing correction

[Radial solver](local.cu) · [Initial values](local.py) · [Angular sums](angular.py) · [Host measurements](optics-host.json) · [T4 benchmark](../forward/optics.py)

The two changes are independent. Both retain the physical wavenumbers,
line-of-sight source times and distances of each cosmology. The defaults
still evaluate the original moving FP64 Debye expression and all Wigner
angles. Each alternative changes the numerical projection. An HMC
acceptance test with that projection targets the modified numerical
likelihood.

## Local Bessel solution

In the oscillating part of the integrand the native kernel calls two
Debye expansions at every argument. In a physical example this region
accounts for 63.3% of all combinations of multipole, wavenumber and
time. About 33.2% are below all three radial cutoffs. The remaining
3.5% need the tabulated transition.

Define $u(x)=xj_\ell(x)$ and $L=\ell(\ell+1)$. Then

$$
 x^2u''+(x^2-L)u=0,\quad
 u'= (\ell+1)j_\ell-xj_{\ell+1}.
$$

Initialize $u,u'$ with the same double-precision Debye expansions on
a grid of half-integers up to 8192. For $x=x_0+h$ at the nearest such
node, $|h|\le 1/4$. Expanding $u=\sum a_n h^n$ with $r=1/x_0$ yields

$$
 (n+2)(n+1)a_{n+2}=
 [r^2(L-n(n-1))-1]a_n-2rn(n+1)a_{n+1}
 -2r a_{n-1}-r^2 a_{n-2},
$$

where coefficients with negative indices vanish. Horner evaluation
gives $u,u'$ together. It then takes only algebra to reconstruct
$j=u/x$, $j'=(u'-j)/x$ and
$\phi_2=(3L/(2x^2)-1)j-3j'/x$. The spin normalization follows the
native prescription. The existing analytic Bessel JVP also applies
in this region. Its difference from the derivative of the piecewise
numerical approximation is a discretization error.

The --local-radial option selects degree 10 with float64 or degree 8
with float32. The argument and centered displacement are formed in
FP64 before casting the displacement. Phase accuracy is important at
large $x$. All three native cutoffs must be passed before switching to
this path. Outside the precomputed range the direct formula remains
active. The transfer accumulation, physical inputs and spectrum outputs
stay FP64. The kernel checks the descending-distance assumption through
the JAX adapter before returning usable spectra.

## Angular projection

The Wigner functions are orthogonal. The unlensed correlation term
can be integrated analytically, leaving only the change due to lensing,

$$
 \widetilde C_\ell=C_\ell+2\pi\int_{-1}^1
 d^\ell_{mn}(\mu)\,\big[\widetilde\xi(\mu)-\xi(\mu)\big]\,d\mu .
$$

The four correlation combinations retain ABCMB's original angular
factors, including the finite-multipole corrections. Form the difference
before summing over multipoles, using expm1 for the small changes in
attenuation. The large low-multipole temperature signal never enters
the numerical inversion of the difference. This allows FP32 sums and
an optional angular window. The same subtraction and angular-locality
principles are used in [DISCO-CMB](https://github.com/cosmo-sims/DISCO-CMB).
The recurrence here uses ABCMB's own coefficients and full-sky formulas.

With --angle-fraction 1, all angles remain. For a fraction $f<1$ of
$\pi$, retain $\beta\le f\pi$ and taper the last fifth of the interval
with $1-10t^3+15t^4-6t^5$, where $t$ spans zero to one in the taper.
This is a numerical approximation. --angle-precision float32 selects
FP32 table storage and correlation sums after FP64 Wigner generation.
Only the correction is converted back and added to the original
FP64 unlensed spectrum. Without lensing the result is the original
spectrum at any allowed angular cutoff.

## Host experiment

The [two seeds](../stage/points.json) use 130 projected multipoles,
2496 wavenumbers and 499 source times derived from 500 saved states.
A host build of the CUDA radial code and JAX CPU angular sums share
one primary perturbation history per cosmology. The NumPy clipy
backend scores each result with the same foreground parameters.
Columns below give the largest absolute change over the two seeds
from direct Debye and the complete native angular sums, rounded up. All SimAll
components were unchanged.

| Variant | TT maximum change in D (microkelvin squared) | Total log likelihood |
|---|---:|---:|
| Local radial FP64 | 0.00000129 | 0.000000006 |
| Local radial FP32 | 0.00002481 | 0.00000231 |
| Full-angle correction FP64 | 0.00000444 | 0.000000896 |
| Angle fraction 1/8, FP64 | 0.001004 | 0.000242 |
| Angle fraction 1/8, FP32 | 0.001015 | 0.000289 |
| Angle fraction 1/16, FP32 | 0.01019 | 0.001154 |
| Both FP32 options, angle fraction 1/8 | 0.001017 | 0.000279 |

The angular table for fraction 1/8 with FP32 storage is about 82.7 MiB
versus 1322.3 MiB originally. The local radial solution adds 16.25 MiB
in FP32 to the original 14.9 MiB table. The [data](optics-host.json)
include TT, EE, BB, TE in order, with errors in D and relative norms.
The host comparisons include no GPU timing or posterior bias estimate.

## Running the comparison

In the [CUDA setup](../operator/device/README.md) use

~~~sh
JAX_PLATFORMS=cuda,cpu python hmc/forward/optics.py optics --descending
~~~

The driver alternates forward and reversed variant order across
physical input pairs, synchronizes the device and saves both spectra
and all six spectral directions. For separate corrected-HMC runs,
the same projection can be selected by adding --local-radial float32
--angle-fraction .125 --angle-precision float32 to
[run_tangent.py](../TANGENT.md). A checkpoint requires the same
configuration as the initial session.
