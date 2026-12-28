# Integrating through changes of approximation

[Kernel](evolve.cu) · [Time geometry](events.cu) · [Rodas5P](rodas.cu) · [Mixed derivatives](mixed.cu) · [Numerical checks](event-checks.json)

The earlier [physical finite differences](../../projection/MOVING.md)
became noisier at small density increments. One source is the change
of branch inside an accepted Runge-Kutta step. Two neighboring cosmologies
can switch approximations at different stages of a trial. A derivative
computed with the same sequence of Boolean comparisons misses this change.

## Separate the events from the trial mesh

The optional --align-events flag stops each trial at the next boundary.
At fixed wavenumber the first two boundaries solve $k\tau(t)=30,31$
for $t=\log a$. They start the massless neutrino fluid approximation
and the massive neutrino fluid closure. Locate the bracket in the same
background knots used by the equations, then take two Newton steps in
the six-point interpolant. For a parameter direction $p$,

$$
t'_e=-\partial_p\tau(t_e,p)/\partial_t\tau(t_e,p).
$$

All trial stages use one branch, even when a stage abscissa exceeds
one. The next trial starts with the new branch. For a time at fraction
$u$ between consecutive boundaries $a,b$, propagate
$t'=(1-u)a'+ub'$ and $h'=h(b'-a')/(b-a)$ for the step length $h$.
Adjust dense output for the displacement of the requested save time.
This differentiates a mesh with fixed fractional locations and ignores
derivatives of acceptance decisions and controller gains. The radiation
streaming cut is the existing discrete ABCMB threshold with zero
derivative. A cut equal to today's final time has no active interval.
The unaligned driver also handles this case.

For the first physical seed a host experiment formed the pullback of
the smooth Planck score to the 200 by 500 by 25 saved state array
$Y$. The following diagnostic contracts this single fixed pullback
with the difference between two-sided host histories and the previous
CUDA directional derivative of $Y$, using a step of 0.04 proposal
units. Geometry and all other dependencies outside $Y$ stay fixed.
Only the finite-difference histories change across columns.

| Direction | Previous switching | Aligned boundaries |
|---|---:|---:|
| Baryon density | -0.008882 | +0.000502 |
| Cold dark matter density | -0.018034 | -0.000242 |
| Reduced Hubble constant | +0.002256 | +0.000000875 |
| Optical depth | -0.0000659 | +0.00000703 |

This isolates one source of numerical noise. It does not measure the
new end-to-end derivative error. The separate smooth-RSA column in the
data is an exploratory host ablation only.

## Reuse a stage factorization

The optional --ode-method rodas5p uses the W-transformed Rodas5P method
(Steinebach, BIT Numerical Mathematics 63, 27, 2023). The
[coefficients](rodas5p.json) are transcribed from modax 0.9.0 under
the [MIT license](NOTICE.txt). For the linear non-autonomous system
$y'=A(t)y$, all eight increments use the left matrix
$M=I-\gamma h A(t)$. They satisfy

$$
 M k_i=\gamma h\left[A(t+c_i h)
 \left(y+\sum_{j<i}a_{ij}k_j\right)+h d_i A_t(t)y\right]
 +\gamma\sum_{j<i} C_{ij} k_j .
$$

The same [warp factorization](lanes.cu) serves each solve. The
sensitivity equation for right-hand side $r$ is
$M\,\delta k=\delta r+\gamma(\delta h A+h\delta A)k$.
The mixed terms in $\delta(A_t y)$ include the time displacement of
the evaluation point and the nonlinear radiation substitution in
the background coefficients. The final increment supplies the local
error estimate. Both the continuous extension and its derivative use
the Rodas5P coefficients. Kvaerno5 remains the default.

The --descending flag only changes block order to start long modes
earlier. It does not reorder output. All flags are opt-in on the CUDA
scalar research path.

## Evidence before the integrated GPU comparison

On one Tesla T4 an earlier forward-only prototype evolved 400 modes
with 103 state entries, 500 saved times, two precomputed physical
backgrounds and identical 0.03 maximum step. The means over four warm
launches were 0.88391 s for Kvaerno5, 0.79974 s with descending mode
order and 0.53778 s for descending Rodas5P. The order change alone
produced identical results. These timings exclude background,
projection, likelihood and gradient work. The prototype did not
align the fluid switches. The two larger step caps in the raw data
are separate experiments and are not available in this driver.

A host harness executed the CUDA lane and stage equations using
cooperative contexts. In five regimes and four physical directions,
the worst best-of-three relative error of the Rodas5P stage update was
$2.92\times10^{-9}$. The test imposed branch flags and perturbed the
input state, time and step length. In a full aligned trajectory at
mode index 140, both solvers agreed with separate host tridiagonal
solves to better than $3\times10^{-15}$ in the relative history
norm. The stiffest tested mode used different adaptive meshes and
differed by $2.44\times10^{-8}$. The zero-cut regression output all
500 timestamps. These checks cover selected inputs only.

## Reproduction

From research/planck in the [CUDA environment](README.md), use

~~~sh
JAX_PLATFORMS=cuda,cpu python hmc/forward/evolution.py methods --differences
~~~

The [driver](../../forward/evolution.py) builds one pair of backgrounds
and one set of physical inputs per common point. It measures each
kernel with explicit synchronization, checks all saved times and
compares the reordered history bit for bit. The same moving FP64
projector and angular geometry follow each solve. Directional columns
are active only in the dual pass. The --differences option perturbs
each cosmological parameter and resolves the full primal problem.
The [host tests](../../../../../pytests/test_device_events.py) exercise
the implicit roots, collapsed intervals and configuration guards.
