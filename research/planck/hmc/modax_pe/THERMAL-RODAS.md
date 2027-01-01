# One factorization per adaptive thermal step

[Integrator](thermal_rodas.py) · [Numerical tests](test_thermal_rodas.py) ·
[Host measurements](thermal-rodas-host.json) · [Sky comparison](thermal_sky.py) ·
[Analysis](thermal_sky_report.py) · [Parallel dense output](THERMAL-SAVES.md)

## Why the host matters

In the [164-mode comparison](GROWTH-GUARD.md), 16 cosmologies occupied
about 247 ms of warm GPU time for perturbations, projection and scoring.
The median CPU production interval in that experiment was longer.
Overlapping two stages with times $t_H$ and $t_D$ can approach
$\max(t_H,t_D)$ per batch in a steady stream. A faster perturbation
kernel alone cannot remove a host bottleneck.

The four kinetic phases in HyRex 0.2.0 evolve either one state or the
electron fraction and matter temperature. A generic implicit Runge-Kutta
method solves nonlinear stage equations. Different numbers of iterations
in each lane also affect vectorized groups. This experiment keeps the
atomic rate functions, Saha panels, tolerances, event predicates, output
times, quadrature and FP64 chemistry. It changes the integrator for
all four phases or only the hydrogen phases, including their continuous
extension. The original Kvaerno3 method remains the default.

## Thermal solver

For $y'=f(t,y)$, $t=\log a$, compute $f_0$, $J=\partial_y f$ and
$f_t=\partial_t f$ at the start of each attempted step $h$ by one
forward linearization. Factor $M=I/\gamma-hJ$ once. Solve the eight
successive systems

$$
 M k_i = h f(t+c_i h, y+\sum_{j<i} A_{ij}k_j)
          + h^2 d_i f_t + \sum_{j<i} C_{ij} k_j .
$$

The implementation reads the W-transformed Rodas5P tableau and dense
coefficients from the locked modax 0.9.0 module (Steinebach, BIT
63:27, 2023). This small CPU solver uses JAX and Diffrax. The large
perturbation systems still use the separate GPU implementation.
The eighth increment supplies the embedded error estimate. A failed
trial is retried under the adaptive controller. For
$s=(t_{\rm out}-t)/h$, the interpolant is

$$
 (1-s)y+s\{y_1+(1-s)[W+s(D+sH)]\},
$$

where $W,D,H$ are three fixed linear combinations of the increments.
This keeps the parallel save lookup and the original event padding.
Derivatives of the time-dependent rates are required even for a
value-only thermal history. A change in accepted knots can change a
discrete event time. A difference at a switch must be measured in
the final scores, even with identical tolerances and equations.

## Two-worker host measurement

The [replay](thermal_rodas_replay.py) on AMD EPYC 9V74 used a quota
of four CPU cores with five logical CPUs visible. Two workers each
processed eight parameter points. Both methods consumed 72 groups
of 16 points. The first group supplied warmup. Alternate ABBA and
BAAB and average each method's two calls for each warm input.
The timer includes packing the host response and excludes encoding
the 200-mode perturbation input and everything downstream.

| Host measurement | Kvaerno3 | Rodas5P |
|---|---:|---:|
| Setup including compilation, s | 86.59 | 55.55 |
| Median per 16 points, ms | 342.50 | 237.59 |
| Mean per 16 points, ms | 365.84 | 253.44 |
| Faster groups out of 71 | 10 | 61 |

The paired median speed ratio was 1.398. Its 10th and 90th percentiles
were 0.863 and 2.301. The host was shared, and setup ran in the order
shown. CPU timing cannot establish the change in sampling throughput.

All 230,400 RSA switching times and the initial states agreed exactly.
Define the discrepancy as $\max |b-a|/(1+|a|)$ with Kvaerno3 as $a$.
For 576,000 physical output times the maximum was $5.57\times10^{-9}$
or less. For the full coefficient array, the largest discrepancy was
0.01968 in the RSA velocity coefficient multiplying the baryon velocity
divided by $k^2$. On the union of potentially active RSA stencils this
fell to $4.22\times10^{-9}$ or less. That check starts four grid cells
before the earliest switch of either solution for each cosmology.
The opacity discrepancy over all knots reached $4.86\times10^{-4}$.
The spectral comparison retains the entire table.

## Sensitivities at the end of helium recombination

The [all-species replay](thermal-joint-host.json) and
[hydrogen replay](thermal-hydrogen-host.json) each use the same 72
pairs drawn from the 32 chains. The control is the mapped Kvaerno3
response including the panel Saha solver, late optical-depth direction
and order-four cell integrals. The trials use parallel dense output.
The thermal solve and its four dynamical derivatives run on the CPU.
The [audit](thermal_columns.py) checks valid lengths and padding and then
evaluates the installed interpolators at 6,145 common values of $\log a$
in $[-12,0]$. Comparing internal array indices directly would mix
physical differences and changes in the padded grid.

| Maximum scaled difference from the control | All Rodas5P | Only hydrogen |
|---|---:|---:|
| Free electron fraction | 2.00e-4 | 4.69e-7 |
| Electron response | 1.20e-1 | 5.10e-5 |
| Matter temperature response | 8.14e-4 | 8.15e-4 |
| Opacity response | 2.81e-3 | 4.00e-5 |
| Drag response | 5.26e-2 | 2.31e-5 |
| Output-time response | 1.46e-5 | 1.46e-5 |
| Start, RSA switch and initial-state responses | 0 | 0 |

HyRex ends its full helium interval at the first accepted step with
$x_{\rm HeII}<10^{-4}$. Changing the integrator changes the event
bracket. The largest drag response difference with all species changed
occurs at $z=1707.48$ in the baryon-density direction. Retaining the
original helium solver reduces this maximum by over three orders of
magnitude. Neither method supplies an implicit root derivative of the
threshold. The agreement measures fidelity to the control, not the
accuracy of the physical derivative at a discrete transition.

Each input used ABBA or BAAB ordering. The two host sessions were
separate and shared CPU resources with compilation. Median ratios of
paired times relative to each session's control were 1.428 (56 of 72
faster) and 1.452 (59 of 72 faster), respectively. The median durations
were 187.7 to 126.3 ms and 182.1 to 135.6 ms per pair. This includes
the thermal response and excludes perturbations and the likelihood.
The two speed ratios do not resolve which variant is faster.

## Reproduction

Use the [replay population](PRIMARY-REPLAY.md) and the environment in
[RUN.md](RUN.md). The two host measurements use different modes.
The last two commands examine how recombination sensitivities propagate
through the moving transfer times. The sampler flag only changes the
physical endpoint and its radial reference in a frozen-proposal run.

~~~bash
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu MODAX_TARGET=cpu
python -m modax_pe.thermal_rodas_replay replay.npz host.json
python -m modax_pe.thermal_lu_replay replay.npz rodas response.json
python -m modax_pe.thermal_lu_replay replay.npz hydrogen hydrogen.json
~~~

In a fresh GPU shell and an empty work directory the three-way sky replay
uses the same 164-mode controller, five-field observer, projection rules,
Plik TTTEEE, Commander TT, SimAll EE and priors for all three histories.
It builds the reference geometry independently for each method. Cycle
through the six device orders, mirroring each order on the host. All
times are synchronized. The replay is serial to separate the CPU,
transfer and GPU times. The per-mode adaptive step counts and
the individual spectra are retained. Use the same paired and tight
CLASS directories as for the original replay analysis.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" regimes replay.npz --thermal-replay
JAX_PLATFORMS=cpu MODAX_TARGET=cpu JAX_ENABLE_X64=true \
  python -m modax_pe.thermal_sky_report out "$PAIRED" "$TIGHT" comparison.json
~~~

For an experimental sampling run from the repository root, use a
new work directory and the two [verified inputs](RUN.md#selectable-32-chain-settings).

~~~bash
bash research/planck/hmc/modax_pe/planck2018.sh combined164 "$INPUTS" "$WORK" \
  --thermal-rodas hydrogen --install
~~~
