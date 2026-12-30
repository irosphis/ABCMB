# Reuse the exponential between neighboring lensing multipoles

[CUDA sums](angular_sum.cu) · [Launch options](angular_batch.py) ·
[Host replay](test_angular_batch.py) · [Measured control](ANGULAR-BATCH.md)

## A geometric sequence of ratios

The shared multipole kernel consumes the contiguous physical sequence
$\ell=2,3,\ldots$ and evaluates the same attenuation in the four
temperature and polarization correlations. Write $s$ for the angular
variance and $A_\ell=\exp(-\ell(\ell+1)s/2)$. For a fixed angular node,

$$
  r_\ell = \frac{A_{\ell+1}}{A_\ell} = \exp(-(\ell+1)s),\qquad
  r_{\ell+1}=r_\ell\exp(-s).
$$

Set $A_\ell$ and $r_\ell$ from their definitions at the start of every
24-multipole span. The ratio kernel advances the two products within
the span, reusing the same $\exp(-s)$ step. For small $s$, the relative
error in the small difference $r_\ell-1$ can become large. The offset
kernel stores $u_\ell=r_\ell-1$ and $d=\exp(-s)-1$ using expm1. It
then updates them with two fused multiply-adds,

$$
  A_{\ell+1}= A_\ell + A_\ell u_\ell,\qquad
  u_{\ell+1}= u_\ell + (1+u_\ell)d.
$$

Resetting at each span limits accumulation of rounding errors. The
last span can be shorter. This replaces 24 exponentials by three in
each complete span, without changing the Wigner functions, angular
weights, input spectra or multipole range. The exponential count
does not predict wall time. The new dependence between neighboring
multipoles can constrain instruction scheduling.

The six-column computation still evaluates the analytic derivative
$\partial_s A_\ell=-\ell(\ell+1)A_\ell/2$. The same computed value
multiplies the shear, variance and spectrum terms. Derivatives refer to
the continuous expression, up to floating-point rounding. Neither
recurrence is valid on an irregular or subsampled multipole axis.

## Verification

The host replay checks all 3,761 multipoles with seven distinct
variance values, including zero and near-zero inputs. It compares
the output and analytic partial sums against direct exponentiation.
The check scales absolute differences by the maximum absolute sum of
each channel and angular lane to cover cancellations. Both scalar and
seven-column paths use the same C++ body as the device.

Use the archived physical powers from [the grouped run](ANGULAR-BATCH.md).
Run the following command in the pinned GPU environment. It holds the
two-sky grouping fixed and rotates and reverses the three execution
orders. Run the second command in a separate CPU process with the
Planck data. The direct exponential remains the default.

~~~bash
JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false \
    python -m projection.angular_bench physical.npz out/angles --cuda \
    --batch-skies --attenuation --count 36
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true \
    python -m projection.angle_scores out/angles "$DATA" scored
~~~
