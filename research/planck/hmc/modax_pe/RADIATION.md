# Why a ceiling in log scale factor can dominate the step count

[Coordinate code](radiation_time.py) · [Host replay](trial_history.py) ·
[Scores, histories and counters](radiation-host.json) ·
[Reference refinement](HOST.md) · [Optical-depth work](OPTICAL-DEPTH.md)

[Separate primary and sensitivity time resolution](ANCHOR.md)

## Physical origin and algorithm

In radiation domination, $aH\propto 1/a$. With $x=\ln a$, the
streaming phase changes at a rate $d(k\tau)/dx=k/(aH)\propto ka$.
An upper limit on $\Delta x$ spends many steps before the phase
changes appreciably. The [measured lower bound](OPTICAL-DEPTH.md)
accounts for 97% of the first-interval attempts in the two-row test.
Simply disabling the limit had already moved one Planck score by
0.118 against the tighter ABCMB reference.

Introduce a fixed, parameter-independent variable

$$
s=\operatorname{asinh}(a/a_r),\quad a_r=10^{-4},\qquad
\frac{dy}{ds}=\coth s\,F\!\left(y,\ln(a_r\sinh s),p,u\right).
$$

This choice is nearly linear in $a$ at early times. The maximum
step of 0.03 now applies in $s$. Its local stretch relative to
the logarithmic coordinate is below 1% once $a>7.06\times10^{-4}$.
The numerical discretization changes. The physical equations,
wavenumbers, switches, output times and tolerance inputs stay fixed.
The pivot was chosen to approach the original rate by recombination.

The implementation transforms the interpolation knots and multiplies
the Hermite slopes of all background and sensitivity fields by
$dx/ds$. The sparsity graph is unchanged. A moving-boundary correction
in physical time remains valid since
$F_s\,ds_b/dp=F_x\,dx_b/dp$ for this parameter-independent clock.
The same reasoning applies to the moving saves. The sampled RSA
rule remains [a discrete first hit](SWITCHES.md).

## Numerical outcome

The FP64 host comparison uses two real positions, 200 waves, four
physical evolution derivatives and 500 requested times. Both variants
use the early system, the split quotients, the compact table and one
direction per copy. The earlier 208,000-attempt control without split
quotients differs by eight trials. Count one physical trajectory per
mode below, excluding repeated primal copies.

| Attempts | Log time | Radiation time | Historical DISCO-EB, FP32 |
|---|---:|---:|---:|
| $k\le0.01$ | 53,723 | 50,646 | 19,869 |
| $0.01<k\le0.5$ | 136,258 | 114,125 | 34,411 |
| $k>0.5$ | 18,027 | 14,121 | 5,020 |
| All | 208,008 | 178,892 | 59,300 |
| Rejected, included above | 7,307 | 7,978 | 3,060 |
| Floor imposed by the ceiling | 162,710 | 130,769 | n/a |

The arithmetic saving is 14.0% of trials. Most of it comes before
UFA, where 103,895 becomes 74,865. The middle band still accounts for
79,714 of the remaining 119,592 excess attempts relative to the
[earlier DISCO control](../forward/COUNTS.md). That control has its
own background, closures, state definitions and error weights. These
ratios describe work, not wall time. CPU jobs ran under variable load.

Both histories were projected using the same moving FP64 radial
prescription, lensing and priors. The table gives signed changes in
the sum of Plik TTTEEE, Commander TT and unmodified SimAll EE against
the tighter ABCMB R4 calculation. Reconstruction data are absent.

| Quantity | Log time | Radiation time |
|---|---:|---:|
| Log likelihood change, point 1 | −0.009130 | −0.006760 |
| Log likelihood change, point 2 | −0.004788 | −0.004752 |
| Relative L2, primal history vs R4 | 4.58e−7 | 9.58e−5 |
| Maximum absolute TT difference in $D_\ell$, µK² | 0.107115 | 0.105289 |
| Maximum absolute TE difference in $D_\ell$, µK² | 0.002069 | 0.002071 |

The largest state change is in late CDM density at the highest
wavenumber. The actual score changes between clocks are +0.002369
and +0.000036. Both lowE lookups are unchanged. The six scaled smooth
force coordinates change by 0.529% and 1.254% in relative norm.
Holding the spectral cotangent fixed reduces these discrepancies to
0.127% and 0.092%. A small change in total score can coexist with a
larger change in the derivative of that score.

A separate CPU Cobaya process replayed eight spectra, including two
other hierarchy controls, with component discrepancies below
$1.4\times10^{-12}$. This checks the interface with the same
likelihood implementation. It does not establish independent
agreement with native clik. The radiation clock remains opt-in.
For the split sampler a changed force must still pass the FP64
endpoint acceptance test.

## Accelerator compatibility

The CUDA Enzyme build in the pinned environment reports a missing
forward derivative for `__nv_sinhf`. Directly subtracting two
exponentials loses significant digits for small $s$. The CUDA
specialization evaluates an odd polynomial by nested multiplication.
It uses degrees 37 and 49 in single and double precision respectively,
with all positive terms. The physical interval ends at
$\operatorname{asinh}(10^4)<10$. The [tests](test_radiation_time.py)
cover the function and its first two time derivatives up to 11.
The CPU control uses the library hyperbolic sine. Numerical agreement
of the scalar expressions does not guarantee identical adaptive paths.

## A change of state variables that did not earn a sampling option

One concern is the small amplitude of the growing adiabatic mode
outside the horizon. Many nonmetric fields are $O((k\tau)^2)$ or
smaller, while the initial metric variable remains of order unity.
An [experimental basis](growth.py) uses $D=1+(H_r/(ak))^2$, with
$H_r=2.16\times10^{-6}$ per Mpc fixed in every cosmology. This
constant sets a numerical normalization only. Write $z_0=y_0$ for
the metric and $z_i=D y_i$ for the other early variables. For
$x=\ln a$ and linear $F$ including frozen entries, define
$w=D y=(D z_0,z_1,\ldots)$ and scale the frozen entries too. Then

$$
z_0'=F_0(w)/D,\qquad z_i'=F_i(w)+(2/D-2)z_i .
$$

The change and its inverse act at fixed time, between the two
moving-boundary corrections. The extra Jacobian terms are diagonal.
The [operator tests](test_growth.py) include the basis columns,
nonzero frozen fields, time variation and parameter derivatives.
A T4 binary including the transformed callback and nested Enzyme
derivatives compiled offline. This is a compilation result only.

The [two-position host replay](growth-host.json) took 179,717
attempts against 178,892 without the rescaling. The maximum relative
L2 error in one full history derivative grew from 0.55% to 12.63%.
The largest changes were in the high-wavenumber matter transfer.
The relative spectral derivative discrepancy against log time reached
1.54%. The final smooth-force differences against log time were 0.61%
and 0.98%. A better final force at one point cannot compensate for
the deterioration of the individual derivatives. A nonsingular change
of variables can change the effective error norm and the discretized
stiff system. The experimental basis is excluded from the sampler CLI.

## A bounded change of time

In a radiation and matter background, $d\tau/da$ is proportional to
$(a+a_{\rm eq})^{-1/2}$. Use the associated log conformal time as
a numerical coordinate $s$. A fixed $a_{\rm eq}=1/3400$ defines this
chart for all models. The actual expansion rate still comes from ABCMB.

$$
r=e^s=\sqrt{1+a/a_{\rm eq}}-1,\qquad
a=a_{\rm eq}r(r+2),\qquad
\frac{d\ln a}{ds}=\frac{2(r+1)}{r+2}.
$$

The last factor is between one and two. This keeps the scale of the
early log steps and allows larger steps in matter domination. The
input transform evaluates $r$ as a quotient to avoid cancellation.
We transform the Hermite slopes and evaluate moving boundary
corrections in the physical coordinate, as in the radiation test.

The [host run](horizon-host.json) used 182,651 attempts, of which
8,311 were rejections. The ceiling alone only required 117,794.
The remaining attempts increased, especially in the late phases,
so the lower floor did not yield the fewest total attempts.
The two log likelihood changes relative to the log-scale-factor
integration were $-0.00083$ and $+0.00801$. The relative scaled
force differences were 0.61% and 1.44%. An independent CPU
Cobaya adapter checked the same spectra to $2.73\times10^{-12}$
per component. This coordinate stays opt-in. The radiation clock
took fewer attempts and had smaller worst-case score and force
differences on these two points.

## Reproduction

Use the pinned joint environment in a separate CPU process with
the HMC directory and repository root on the module path. Supply
the packed physical input archive containing `k`, `table`, `start`,
`cut`, `initial` and `saves`. Each array digest and the solver
overlay digest are in the host report.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MODAX_TARGET=cpu
export NUMBA_NUM_THREADS=2 NUMBA_THREADING_LAYER=workqueue
export XLA_FLAGS=--xla_cpu_enable_fast_math=false
python -m modax_pe.step_limit .clock-lib --step 0.03
export PYTHONPATH="$PWD/.clock-lib:$PYTHONPATH"
python -m modax_pe.trial_history dual.npz log --axis log
python -m modax_pe.trial_history dual.npz radiation --axis radiation
python -m modax_pe.trial_history dual.npz horizon --axis horizon
```
