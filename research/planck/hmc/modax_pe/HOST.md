# ABCMB with modax on a fixed Planck input

[Implementation](README.md) · [Numerical tables](host-audit.json) · [RSA tables](switch-audit.json)

## What this test can decide

The calculation below checks the perturbation dynamics, data hand-off,
and differentiation of physical inputs. A separate on-device comparison
is needed to choose an implementation. Wall times of concurrent host runs
are unsuitable for ranking GPU backends. All likelihood changes below use
the original Planck 2018 Plik TTTEEE, Commander TT and SimAll EE terms
without lensing reconstruction. The lensed spectra include the deflection
of CMB anisotropies. The final column in the score files is a shared prior.

Both cosmologies are the seed rows in [points.json](../stage/points.json).
The inputs include the original ABCMB thermal history and its four
derivative columns. The reference and candidate produce a 500 by 25
history on each of 200 modes per cosmology. The same double precision
radial, angular and lensing procedures project the 400 histories before
scoring. The projection uses the host arithmetic version of the radial
kernel. The evolution comparison uses a fixed clock. Separate controls vary
the clock.

## Evolution and the step ceiling

Reference R4 uses the aligned host implementation of Rodas5P with a
maximum step of 0.0075 in ln(a), 0.04 times the nominal absolute and
relative tolerances, and 8192 allowed attempts. Six of 400 trajectories
ran out of attempts with the original *control* limit of 4096, so that
incomplete control was discarded. The successful control needed up to
4523 attempts. R2 uses 0.015 and 0.2 times both tolerances. The two
nominal solvers use the same three ABCMB wavenumber tolerance tiers.
The host implementation shares the physical equations with the custom
CUDA implementation. R4 is a numerical refinement reference, independent
of the modax integrator but subject to shared modeling errors.

| Evolution | Attempts | Rejected | History relative L2 vs R4 | Change in log likelihood, row 1 | Row 2 |
|---|---:|---:|---:|---:|---:|
| modax 0.9.0, compact, no ceiling | 132646 | 10677 | 2.816e-4 | +0.087121 | -0.118379 |
| modax, compact, 0.03 ceiling | 208000 | 7306 | 4.559e-7 | -0.009130 | -0.004788 |
| Host Rodas5P, 0.03 ceiling | 208981 | 11909 | 4.789e-7 | -0.010998 | -0.006971 |
| Host Rodas5P, R2 | 373627 | 14454 | 1.064e-7 | +0.000747 | +0.000296 |
| Host Rodas5P, R4 | 699537 | 17589 | 0 | 0 | 0 |

The ceiling reduces the maximum absolute TT difference over both rows
from 3.254 to 0.1071 square microkelvin in D-ell. TE changes from 0.06702
to 0.002069 in the same units. This metric remains defined through TE
zero crossings. SimAll and the prior stay unchanged at these two points.
Relative to the host solver at the same ceiling, the capped modax
log likelihood changes are +0.001868 and +0.002183. The uncapped
calculation needs fewer trials. Counting those savings as a speedup at
fixed accuracy would obscure the change in spectra.

## Independent checks

* In 12,000 full-matrix checks, the largest absolute difference divided
  by one plus the reference magnitude was 1.17e-15 or less. The
  reference is the ABCMB JAX RHS differentiated in all 103 state directions.
  The structural union has 431 nonzero locations.
* Reconstructing the background from eight fields and six constants
  changes the tabulated values by at most 4.55e-12 and four physical
  derivative columns by at most 5.46e-9 using that normalization.
  This is a knot check. Different Hermite interpolants can differ within
  an interval.
* In the public two-block clock and free-streaming test the independent
  reference gives a relative Jacobian L2 error of 6.46e-9 or less. In a
  separate test the complete conformal-time table from a modax block
  feeds ABCMB and HyRex. The maximum error in the h derivative across
  10,000 knots and two rows is 1.04e-6 for this table and 2.97e-3 for
  the original table, against interval quadrature. Tsit5 and Kvaerno5
  here have different tolerances. The largest h error occurs at ln(a)
  near -2.61 and -2.77 respectively. The new table leaves all initial
  times, discrete RSA times and save times unchanged on the two rows.
* The continuous UFA and massive-neutrino fluid roots agree with the
  implicit derivative to 3.1e-16 relative L2 when differentiating the
  two Newton updates. The largest fractional threshold residual is
  1.32e-15. The separate discrete RSA event changes in 67, 16, 5 and 1
  modes across centered omega_c pairs of half-width 1.4e-4, 4.2e-5,
  1.4e-5 and 4.2e-6 respectively. No single smooth derivative describes
  a finite step across that jump. The original grid remains in the target.

## Derivatives of the physical histories

The four physical directions are omega_b, omega_c, h and tau_reion.
Each joint Enzyme run produced the same primal history and the same
per-mode counters as its own single-value run. The table compares
the first row with the centered differences of a separate aligned
host Kvaerno5 solve. The error is a relative L2 norm over the modes
whose discrete RSA times agree on both sides, all times and saved
fields. The last column uses the previous ABCMB Kvaerno5 tangent
control on exactly that same subset.

| Parameter | Half step | Modes | modax, no ceiling | modax, ceiling 0.03 | Kvaerno5 tangent control |
|---|---:|---:|---:|---:|---:|
| omega_b | 0.000006 | 198 | 0.02167 | 0.02150 | 0.02165 |
| omega_c | 0.000042 | 184 | 0.00887 | 0.00903 | 0.00954 |
| h | 0.000132 | 200 | 0.000318 | 0.000091 | 0.000621 |
| tau_reion | 0.000288 | 200 | 0.02871 | 0.000381 | 0.000362 |

For the optical-depth direction the ceiling removes a large error
concentrated at late times. For omega_b the discrepancy increases
from 0.00615 to 0.0483 as the half step decreases from 0.00002 to
0.000002. The previous tangent also worsens relative to those secants.
These comparisons involve different numerical integrators, can amplify
adaptive-integration error and do not establish posterior-gradient
accuracy. The device comparison checks same-solver finite differences,
a refined solver and the propagated smooth force separately.

## Effect of the shared clock

With the same R4 host perturbation solver, replacing the native clock
by the shared modax clock changes the two-row history by 9.05e-9 in
relative L2. For the projector we updated the conformal-time table,
today's value and the comoving distance to recombination. Re-encoding
reproduces the full reassembled input coefficients within 5.2e-12
under the same entrywise normalization. The maximum absolute TT and TE
changes in square microkelvin are 0.01129 and 0.000766. The complete
log likelihood changes by +0.001577 and -0.000424. This control isolates
the producer. It is separate from a full modax reader run.

## UFA and EFA root derivatives

For a switch at $k\tau(t_*,p)=c$ and $t=\ln a$, the physical time
derivative is $t_{*,p}=-\tau_{,p}/\tau_{,t}$. A test comparing two
ways of differentiating the *same interpolant* misses a possible error
in the underlying clock. We therefore recomputed the clock at 16
centered pairs of physical inputs, followed by the original Hermite
interpolation and root map. The checks retain the same 181 modes with
active roots in each column at the smallest step. The table reports
relative L2 disagreement with the finite difference of each clock's
own switch times. The raw tables give all four step sizes.

| Direction | Half step | Native UFA | Shared UFA | Native EFA | Shared EFA |
|---|---:|---:|---:|---:|---:|
| omega_b | 6e-7 | 3.86e-5 | 9.51e-9 | 3.96e-5 | 9.72e-9 |
| omega_c | 4.2e-6 | 3.86e-5 | 3.67e-9 | 3.96e-5 | 3.75e-9 |
| h | 1.32e-5 | 1.24e-4 | 1.52e-8 | 1.08e-4 | 7.34e-9 |

The reionization direction is identically zero in this clock. For h,
the independent quadrature has residuals of 1.20e-9 and 9.78e-10.
The smaller steps expose an error floor in the original clock, including
the same error in the two density directions. This comparison supports
a more accurate background producer. The frequency of RSA index changes
and the accuracy of the complete spectral score require separate checks.

## Reducing the late systems

The physical approximation gates give exact zero right-hand sides for
many coordinates after the massive-neutrino transition. We retained the
first two 103-state systems, then solved for 34 and 7 evolving variables
respectively. An inactive coordinate that still appears in an active
equation enters that segment as a constant, including its physical
sensitivity. Other inactive coordinates pass through unchanged. A
factor $\sqrt{n/103}$ in the error weights preserves the original RMS
norm when $n$ variables evolve.

The two late intervals account for 103,013 of 208,000 trials with the
full capped implementation. All 400 histories completed with the
reduction, and 385 had identical step counts. The largest absolute
trial-count change was eight. The relative L2 history difference was
5.87e-9. The differences in total log likelihood on the two rows were
-1.43e-10 and +1.77e-10. These two tests are sensitive to the projected
signal. They cannot certify tiny pointwise errors for every field.

## Offline compilation for a T4

We compiled the compact unrolled modax reader for compute capability
7.5 using the packaged CUDA compiler, without a GPU attached. The
kernel has one thread per trajectory and 32 threads per block. The
compilation covers the reader and the joint Enzyme solve. The following
numbers are static cuobjdump resource reports. They do not measure
peak memory or execution time.

| Physical columns | Image bytes | Registers per thread | Stack bytes per thread |
|---|---:|---:|---:|
| 0 | 1,363,816 | 255 | 15,504 |
| 4 | 3,510,184 | 255 | 79,472 |

The two-row ensemble launches only 13 blocks per segment. Even with
perfect scheduling it cannot place one full block on each of 40 T4
multiprocessors simultaneously. For that batch, reducing the arithmetic
within each thread does not remove the concurrency limit. The cooperative
CUDA control and a larger ensemble directly test that limitation.

## Force on the two Planck rows

Each joint evolution supplies four physical directions. Amplitude and
tilt enter the projector, giving a six-column Jacobian $J$. The force
here is the derivative of Plik, Commander and the prior, $G=g_x+J^Tg_C$.
Every score also includes the unaltered discrete SimAll EE term. For
the six cosmological parameters define $D$ as the diagonal matrix of
the proposal scales in [the input file](../stage/points.json). These
are tuning scales, not posterior standard deviations.

| Change from capped to uncapped | Row 1 | Row 2 |
|---|---:|---:|
| $\|D\Delta G\|_2 / \|DG_{\rm capped}\|_2$ | 0.22294 | 0.51797 |
| omega_b, scaled | +0.01329 | +0.01292 |
| omega_c, scaled | -0.24348 | -0.23812 |
| h, scaled | -0.09934 | -0.09737 |
| tau_reion, scaled | -0.87719 | -0.87092 |
| log amplitude, scaled | +0.87896 | +0.87274 |
| tilt, scaled | +0.07226 | +0.07274 |

The difference in the amplitude component can be large even though
this parameter has no column in the ODE. Moving the input spectra also
changes $g_C$. The two uncapped rows were projected separately to stay
within host memory. Re-evaluating the primal with a two-row projector
changed the individual likelihood components by less than 4.3e-11.
The comparison justifies keeping a step ceiling in any matched test.
It does not establish the size of a parameter bias.

## Clock endpoint convention

The original host clock experiments at commit
`f40761da` substituted the final time-table sample for today's time.
The native ABCMB interpolation clips the fractional index to $10^{-6}$
inside its valid range. The resulting discrepancy on the native table
is at most $1.47\times10^{-5}$ Mpc for today's value and
$2.19\times10^{-5}$ Mpc per unit h for its derivative. This matters
when interpreting tiny changes attributed to a clock alone. The
direct endpoint at the newer revision uses the original Hermite
routine, which reproduces the two native values and all four derivative
columns exactly on the host. The original GPU control and sampler use
ABCMB's own background.

The [RSA study](SWITCHES.md) also separates the error in conformal
time from the response of the opacity and from quantization of the
first-hit condition.

## Joint reduction and direction grouping

The capped 34- and 7-variable late systems also ran with all four
physical sensitivities. On the two inputs the joint arrays contain
25 million double-precision numbers. Splitting the four physical
directions into four copies of the primal calculation reproduced this
reduced joint history bit for bit, including step counters in every
phase. These two identical arrays share a single projection. The
agreement concerns the CPU solver. GPU grouping is measured separately.

Compared with the full capped modax history, the relative L2 differences
are 5.87e-9 for the primal and 4.07e-7, 4.73e-7, 8.21e-8 and 3.73e-8
for the four directions in order. The largest change of an individual
component of the log likelihood is 1.74e-10. The relative changes in
the scaled six-parameter force norm are 1.17e-12 and 3.65e-11. The
ratio is the norm of the difference divided by the baseline norm.

With the same reduced width-one solver, changing to the first shared
clock experiment changed the log likelihood by +0.001583 and -0.000417
and the scaled forces by 0.265% and 0.625%. The producer and the thermal
history were reassembled before integration. For the final projection,
the host updated the three clock-dependent quantities described above.
Re-encoding all five arrays agreed with the reassembled inputs to
8.8e-11 in maximum normalized discrepancy. In a separate reverse-mode
check, applying modax.by_forward_mode to the mean of log(1 + y squared)
per row agreed with a direct analytical contraction of the same
physical columns to 1.12e-16. This is a check of the transpose rule.

The separate Cobaya process evaluated all six supplied skies from the
uncapped joint run, the reduced joint run and the first shared-clock
experiment. Maximum absolute discrepancies for Plik, Commander,
SimAll and the prior were 3.19e-12, 2.85e-14, 2.85e-14 and 8.89e-16
or less. Both interfaces use clipy, so this check does not replace a
comparison with the original Planck check values.

## Assembled clock check

At revision `8c0ec851` a second CPU check used the public modax clock
producer inside the complete background and HyRex calculation. The
original conformal-time integrator was replaced with a throwing method
during this check. The primal and the four-column variants each used 265
loop iterations per input, including any rejected steps.
Today's time agrees with the native interpolation of the supplied
table exactly. The largest normalized difference in the packed
coefficients relative to the earlier shared-clock replay was 1.92e-10
or less. The two computations produced identical initial times and
switches. The maximum normalized primal difference between the two
new paths was 1.30e-15. This tests the producer and encoder only. The
historical spectra above have not been relabeled as outputs of this
later check.

## Host compiler issue

The first large CPU sensitivity compilation failed in Numba 0.61.2
on Python 3.12. The generated 103-component expression used Python's
LIST_TO_TUPLE instruction across branches. The `_TupleBlocks` rewrite
in hierarchy.py emits tuples of at most 16 elements and concatenates
them in the original component order. The successful full and reduced
runs used that rewrite. No output from the failing run is used here.

## Scope of the evidence

The host full evolution used modax-solvers 0.9.0 in double precision with
the looped stage implementation. JAX 0.10.2 ran the isolated dynamics.
The producer, interface tests and ABCMB stages also ran with the common
JAX 0.8.1 environment. The local Numba CPU compiler used precomputed
assignment counts in its lowering pass to avoid repeated block scans.
This compilation-only optimization has no place in a host speed claim.
The GPU suite uses the packaged compiler and records first call, warm
calls, solver status and hardware memory. All results here describe two
physical inputs. They do not constrain posterior shifts.
