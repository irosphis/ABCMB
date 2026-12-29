# Parallel increments for two background integrals

[Cell code](cell_integrals.py) · [Timing driver](cell_speed.py) ·
[Host results](cells-host.json) · [Thermal directions](OPTICAL-DEPTH.md) ·
[Split HMC](SPLIT.md)

## Physical equations

Let $x=\ln a$, $\mathcal H=aH$ and $\tau_c$ denote the Thomson
scattering time in ABCMB units. After specifying the species and
cosmological inputs, the conformal time $\eta$ obeys

$$
\eta(x)=\eta(-16.1)+\int_{-16.1}^{x}\frac{du}{\mathcal H(u)}.
$$

Retain ABCMB's analytic radiation branch through $x=-16.1$.
After the original HyRex solve and reionization calculation the
optical depth back to $x$ is

$$
\kappa(x)=\int_x^0\frac{du}{\tau_c(u)\mathcal H(u)},\qquad -10\le x\le 0.
$$

Neither integrand depends on the running value of its integral.
The pinned implementation applies a Kvaerno5 solve to the first
problem and a dense Tsit5 solve to the second. Taking the time steps
in series and differentiating the adaptive solvers is unnecessary
for these two particular equations. The hydrogen and helium equations
still require time evolution. Their input arrays, transition rules
and ODE algorithms are unchanged.

## Implementation

On each of the original intervals $[x_i,x_{i+1}]$, including the
short first interval, use a Gauss rule with nodes $s_j$ and weights $w_j$.

$$
I_i=h_i \sum_j w_j f(x_i+(1+s_j)h_i),\qquad
h_i=(x_{i+1}-x_i)/2 .
$$

Form all $I_i$ in parallel and sum them from the physical boundary.
The optical-depth sum starts at today to avoid subtracting two large
integrals to recover a small late-time value. ABCMB consumes its
original grid and Hermite slopes. JAX differentiates the species,
electron history, parameters and radiation initial value at the
quadrature points. The nodes are independent of the parameters.
This uses the actual time-dependent coefficients at every sample and
changes the numerical integration of the two background tables.

Two subclasses override the providers of these integrals. The enclosing
ABCMB constructors still assemble the physical quantities and all
event times. The split sampler selects this path only for its physical
forces when passed `--late-tau --force-cells 4`. Both sides of the
acceptance test keep the original FP64 background solves. The new option
defaults to zero. The box priors, foreground priors, raw SimAll lookup
and direct perturbation solver are unaffected.

## CPU results

Using the pinned CPU JAX environment on the AMD EPYC 9V74 host,
the first 48 historical positions were run in pairs in alternating
order, after a separate seed pair. Both paths used the atomic-rate
specialization and delayed the optical-depth seed. Each call returned
a complete cosmology and its derivative data. All arrays were
synchronized. This measures the host part before transfer, with no
Planck scoring or device integration.

| Seconds for two positions | Original background | Four-node cells |
|---|---:|---:|
| First call, including compilation | 60.469 | 68.891 |
| Median of 24 warm pairs | 0.2938 | 0.1401 |
| Arithmetic mean | 0.2889 | 0.1483 |

All 24 pairs took less time with the cell method. In a separate
instrumented run of the first 12 pairs, excluding two initial pairs,
the median expansion stage fell from 61.24 to 3.99 ms and the final
background stage from 115.52 to 49.75 ms. The HyRex solve took 91.69
and 91.50 ms respectively. Concurrent CPU load varied. The 2.10-fold
ratio of warm medians applies to these CPU background pairs only.
A second process using the packaged command initialized its own model
and reproduced every packed seed array bit for bit on both paths. The
warm pair medians in that run were 234.92 and 123.19 ms respectively
(1.91 times faster).

For the two anchor cosmologies an [independent calculation](clock_reference.py)
integrates the Friedmann function and its four physical derivatives
with eight Gauss nodes and explicit species formulas. The largest
$|\Delta\eta|/(1+|\eta_{\rm ref}|)$ over all 10,000 knots fell from
$1.02\times10^{-5}$ to $4.23\times10^{-15}$ for the value. The
corresponding maximum over four derivative columns fell from
$2.97\times10^{-3}$ to $1.32\times10^{-14}$, in the $h$ column.
Both share the radiation boundary condition and momentum quadrature.

Holding the computed ionization histories fixed and reintegrating
with sixteen nodes changes $e^{-\kappa}$ by at most $6.35\times10^{-12}$
and its derivative columns by $7.70\times10^{-10}$ with the same
normalization. This is a refinement test of the optical-depth integral.
It has no independent information about recombination accuracy. Over
48 positions both the reionization redshift and the sampled visibility
stop were identical to the original calculation. The largest normalized
change in a transfer-start derivative was $3.79\times10^{-12}$.

## Propagation to Planck

Two real seed positions were replayed with the 200-mode early
hierarchy, log scale factor, the 0.03 ceiling, 500 output times, four
physical evolution directions, full moving radial support and full
angular lensing in FP64. The scoring included Plik TTTEEE, Commander
and the original SimAll lookup. There was no lensing reconstruction.

| Quantity | Position 1 | Position 2 |
|---|---:|---:|
| Log likelihood change relative to original integrals | +0.0015844 | −0.0004217 |
| Log likelihood relative to the tighter R4 evolution | −0.0075454 | −0.0052098 |
| Scaled six-parameter force, relative norm | 0.2654% | 0.6259% |
| Same test with the original spectral cotangent | 0.000440% | 0.000353% |

The R4 row instead compares the cell result directly with the
[historical control](HOST.md), which uses the original background.
The largest absolute band-power changes relative to the original
integrals are 0.01129, 0.000069 and 0.000765 square microkelvin in
TT, EE and TE, including the TE zero crossings. SimAll and the common
prior are unchanged at these two positions.

With a spectral Jacobian $J$ and likelihood response $u$ the complete
smooth spectral contribution is $J^T u$. A calculation with the same
$u$ on both sides isolates $(J_{\rm cell}-J_{\rm base})^T u_{\rm base}$.
For these two positions the change of likelihood response to slightly
different spectra dominates the force difference. This is the reason
to keep the improved integrals in the force and preserve the previous
acceptance calculation during the pilot. A separate CPU Cobaya process
reproduced all four input spectra's component scores within
$4.78\times10^{-12}$ using the NumPy backend of the same clipy library.

## Reproduction

Use the joint CPU environment in [the implementation notes](README.md).
Set HMC to the research/planck/hmc directory and POSITIONS to the
physical fixture used in [the matched runs](DISCO.md).

~~~bash
export PYTHONPATH="$HMC:$HMC/..:$HMC/../../.."
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MODAX_TARGET=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m modax_pe.cell_speed "$POSITIONS" thermal --order 4
~~~

The driver writes both packed pairs for [full hierarchy replay](trial_history.py).
The analytic tests cover both integration directions, the short boundary
cell, the derivative of a moving query, and the radiation initial value.
