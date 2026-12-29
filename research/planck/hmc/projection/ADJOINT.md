# One scalar cotangent for the expensive optical projection

[Implementation](adjoint_sky.py) · [Host results](adjoint-host.json) ·
[Matched device driver](../modax_pe/optical_work.py) · [Source geometry](../modax_pe/SKY.md)

The Planck force needs the contraction of the spectral Jacobian with
**one** likelihood gradient per cosmology. The diagnostic interface
returns all six columns of the Jacobian. Doing this on every HMC kick
also propagates the columns through interpolation, radial projection,
power spectrum integration and angular lensing.

## Choose the boundary between forward and reverse differentiation

Let $u$ collect the shifted coarse fields, distance ratio, long-wave
transfer, lensing power spectrum, primordial amplitude and tilt. The
physical calculation is $C=F(u(p))$ and the target has explicit and
spectral arguments $\ell(x,C)$ with $x=(p,\eta)$ for six cosmological
and 21 nuisance parameters. For one position,

$$
\bar C = \partial_C \ell,\qquad
\bar u = (\partial_u F)^T\bar C,\qquad
g_p = \partial_p \ell + (\partial_p u)^T \bar u .
$$

The six-column and one-cotangent contractions are algebraically
equivalent. This follows from associativity of the two matrix products.
The derivative in the final expression is a sum over fields, times and
waves **within each cosmology**. The batch index never contracts.
The same scalar contraction works for a separately chosen proposal force
if both routes receive the same spectral cotangent.

* The perturbation ODE keeps forward columns and the original event-time
  rules. There is no reverse tape for its adaptive integration.
* The shared time stencil and the small native long-wave CUDA branch use
  their four physical forward derivatives. The latter has a CUDA forward
  interface and requires no custom backward kernel.
* The Limber potential and primordial scalars have six forward derivatives.
  The two primordial parameters affect both primary spectra and lensing.
* One JAX pullback covers the shared wave interpolation, radial operator,
  primordial weighting, combination of the two wave ranges and angular
  lensing. The spectral gradient is evaluated on that same primal sky.
  Raw SimAll remains in the score. Its optional secant is a proposal-only
  contribution with an explicit calibration derivative.

This reordering trades forward columns for reverse intermediates. In
particular it can increase peak storage. It cannot be used to return
individual spectral derivatives for a diagnostic or a pilot metric.

## Host check

Two archived direct ABCMB cosmologies supplied all 200 modes and
500 output times. The reference used six spectral columns in the
shared projection with a native 128-wave contribution at low multipoles.
The test used the same geometry and CPU long-wave integral. With
mixed-precision radial and angular contractions, changing the column
width also changes floating-point accumulation. We isolated this effect
by evaluating the old spectral columns with the **new** score cotangent.
The same physical parameter scales are used in each norm.

| Comparison | Cosmology 1 | Cosmology 2 |
|---|---:|---:|
| Relative smooth-force difference, each route using its own sky | 4.77e-6 | 2.17e-5 |
| Relative smooth-force difference, common cotangent | 1.93e-7 | 2.44e-7 |
| Relative difference including the secant, each using its own sky | 4.90e-6 | 2.18e-5 |
| Relative difference including the secant, common cotangent | 2.54e-7 | 2.54e-7 |

The maximum absolute TT change in $D_\ell$ was 0.00152 square microkelvin.
The largest absolute log likelihood change was below 0.000093. Neither
SimAll value changed. The large reduction when aligning the cotangent
indicates that the small change in forward spectra accounts for most
of the force difference in these two rows. This says little about
device throughput or the tails of the posterior.

## Measuring a device kick

Append `regimes optics` after the mode list in the
[shared projection command](../modax_pe/EARLY.md). The last comparison runs in the
single-precision experiment. It prepares one eight-row physical history
per batch, synchronizes it, and passes the **same arrays** to both
compiled optical functions. The first calls are recorded separately.
The two arms alternate order over six batches. The timer covers field
decoding, projection, the full Planck score and the gradient contraction.
It excludes the background and the ODE. Both arms return all spectra,
score terms and the 27-dimensional smooth gradient. Compare the scores
again in the independent CPU process. The reported memory maximum
covers the entire optical comparison, including both resident executables.
