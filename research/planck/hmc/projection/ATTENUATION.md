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

## Paired T4 result

[All timings and checks](attenuation-t4.json) · [Owner archive](https://drive.google.com/file/d/1SMgxnuaXq7IogEsgp0Bz1rOmKdtwvgBp/view) ·
[Moving projection](moving_angles.py) · [Full-column tests](test_moving_angles.py)

Each measurement used the same two physical skies and fixed Wigner
table at revision `6479a0e`. The joint kernel returns both values and
all six physical derivative columns. The times are medians over 36
device-synchronized calls. The ratios use paired timings. Parentheses
give the 10th and 90th percentiles of those ratios.

| Evaluation | Direct exp, ms | Ratio recurrence, ms | Offset recurrence, ms | exp / offset |
| --- | ---: | ---: | ---: | ---: |
| Value | 29.651 | 25.967 | 26.347 | 1.128 (1.103 to 1.145) |
| Joint | 61.839 | 58.315 | 58.526 | 1.055 (1.049 to 1.077) |

The ratio recurrence had a small speed advantage. The offset method
gave the smaller joint discrepancy. Its worst relative L2 error was
1.36e-13 for the angular results and at most 5.00e-12 for the scaled
score force, compared with 5.19e-13 and 9.12e-11 for the ratio method.
For both methods the largest total log-density change was below
8.49e-11. No SimAll value changed. CPU Cobaya rescored all 12 physical
inputs with a largest component discrepancy below 1.82e-12.
Temporary storage was identical across the methods, 235,392,544
bytes for values and 351,105,608 bytes for the joint evaluation.
Peak board use of 8,425 MiB includes the separate radial replay.

Select the offset recurrence with `--endpoint-sky ordered-offset`
or `--endpoint-sky spin-offset` in the [physical driver](../modax_pe/RUN.md).
The grouped methods without that suffix continue to evaluate the exact
exponential at each multipole. Both paths use the same Wigner blocks
and the same computation of the compact Limber potential. The offset
choice is compatible with the [quintic primary map](MULTIPOLES.md).
Only the angular operator was timed here. Its saving of about 3.3 ms
per pair is one component of a physical evaluation.
