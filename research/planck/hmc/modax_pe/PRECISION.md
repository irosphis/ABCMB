# FP32 in the Enzyme sensitivity solve

[Measured T4 results](FP32.md)

## Failure at a matched step ceiling

On a Tesla T4 the [original reader](https://github.com/irosphis/ABCMB/tree/1d15b73db47eef107e252b67a1e0db48014cfa0a/research/planck/hmc/modax_pe)
completed all 400 forward trajectories of the two-row fixture with FP32
arithmetic and a 0.03 maximum step in log scale factor. With the four
sensitivity directions, 278 trajectories failed. The first two modes
of each row accepted zero steps. At the other end, the largest count
across four intervals was 8192 attempts, including 6804 rejections.
A count of 500 requested times is **insufficient** to detect these
failures. The benchmark rejected this history before projection.

The [observed failure mask](precision-boundaries.json) has an unusually
sharp boundary. The first two modes in each cosmology have small
wavenumber $k$. The final 137 modes in each start at small scale
factor $a$. The following test identifies all 278 failures without
flagging any of the other 122 cases. It uses the numerical values of
$k$ in inverse Mpc and of $a$ in the ABCMB coordinates.

$$
\min(k^8,a_{\rm start}^8)<2^{-126},
\qquad (2^{-126})^{1/8}=1.814586\ldots\times10^{-5}.
$$

We derived this classification after observing the two input rows.
It describes a floating-point boundary in one implementation. The modes and start times are from a
separate saved ABCMB input at identical cosmological coordinates.
The wave array matches by digest.

## Why differentiate twice?

For a tangent $s=\partial_p y$ the augmented ODE contains
$s'=f_y s+f_p$. An implicit Rodas5P step needs derivatives of this
expression with respect to the state and time. The generated modax
code uses a forward sweep of a forward sweep. Only first derivatives
with respect to the cosmological parameters are requested.

Applying the quotient rule to $N/D$ gives
$(N'D-ND')/D^2$. A second application can construct $D^4$. If
$D=a^2$ or $D=k^2$ this creates an eighth power even when the final
mixed derivative is well within range or exactly zero. In modax
0.9.0 the CUDA single-precision linker uses flush-to-zero arithmetic.
Repeated FP32 squaring with flush-to-zero and a reciprocal are visible
in the T4 machine instructions of the small test kernel. The CPU
implementation widens derivative sweeps to FP64 and cannot test this
device behavior. Ignoring sensitivity components in step control by
giving them zero weights would still allow a product of zero and a
nonfinite value to invalidate the norm.

## Opt-in algebraic change

For $t=\ln a$ the alternative expressions are

$$
\frac{C}{a^2}=C\exp(-2t),\qquad
\frac{Y}{k^2}=(Y/k)/k.
$$

The first identity applies to the radiation and massive-neutrino
coefficients of the compact table. The second applies to the metric
and the late photon closure. The new expressions keep the input
coordinates, equations, precision, tolerances, step limit, event
times and error control unchanged. Floating-point rounding can still
change the accepted steps. The original reader remains the default.

The [small CUDA experiment](quotient_probe.py) exercises both forms at
the actual grid starts. It uses an illustrative density numerator and
a unit state. Seed one varies the numerators. Seed two increments $t$.
For the metric the exact mixed derivative is zero. Nonfinite outputs
are recorded in a separate Boolean mask, with zeros only as storage
placeholders. This test does not solve the perturbation system.

The [physical experiment](precision.sh) then uses the full ABCMB
inputs, with the identically named controls of the width sweep.
Each mode must pass all counters and finiteness checks. A successful
integration alone does not establish adequate derivatives.

| Name | ODE arithmetic | LU and stage increments | Columns per thread | Late state | Rewritten |
|---|---|---|---:|---|---|
| cap32 | FP32 | FP32 | 4 | Full | No |
| split32 | FP32 | FP32 | 4 | Full | Yes |
| capped | FP64 | FP64 | 4 | Full | No |
| split64 | FP64 | FP64 | 4 | Full | Yes |
| late | FP64 | FP64 | 1 | Reduced | No |
| late32 | FP32 | FP32 | 1 | Reduced | Yes |
| factors | FP64 | FP32 | 1 | Reduced | No |

The third column reflects the storage of the implicit stage arrays in
modax 0.9.0. The host background, projection, Planck score and boundary
translations keep the double-precision JAX configuration. The control
with FP32 factors alone does not switch the Enzyme sweeps to FP32.

## Reproduction

Follow the [environment and telemetry instructions](README.md) and use
a fresh output directory. The controls have separate process-wide
precision settings and compiler caches. Check the individual exit codes,
the invalid modes and any missing outputs. The cap32 process can exit
nonzero. Its failed call must not be used to estimate throughput.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" precision
cp gpu_samples.csv out/
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.compare out comparison.json
MODAX_TARGET=cpu JAX_ENABLE_X64=true JAX_PLATFORMS=cpu \
    python -m pytest -q "$HMC/modax_pe/test_quotients.py"
~~~

The optional command below repeats only the resident-input CUDA and
reduced modax tests in a fresh directory. It prepares the six extra
two-row inputs via the CUDA scaling step before the one-, four- and
eight-row measurements. Check the scaling records for a stop reason.
A successful process can still skip a size because of memory or time.
This subset skips the finite differences and the Planck scoring stage.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" precision resident
~~~

Use a separate CPU reference environment with Cobaya and clipy.

~~~bash
CLIPY_NOJAX=1 python "$HMC/reference/verify_saved.py" "$DATA" cobaya.json out/score/*.npz
~~~
