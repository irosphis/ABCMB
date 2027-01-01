# One factorization per adaptive thermal step

[Hydrogen clock investigation](THERMAL-CLOCK.md) · [Integrator](thermal_rodas.py) · [Numerical tests](test_thermal_rodas.py) ·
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



## Planck replay on the Colab CPU and one Tesla T4

The [replay revision](https://github.com/irosphis/ABCMB/commit/208527b8b86adc91a18c57fcbdae903744cfcd4a)
ran all three variants on the same 1,152 post-foreground inputs with
the same 164-mode, five-field observer. The first 12 of 72 groups
are excluded from timing. Each host time averages the two mirrored
orders. Projection includes the score, with the original SimAll lookup.
The full replay took 481.73 s. Sampled peak memory was 4,845 MiB.
[Recorded results](thermal-sky-t4.json) include all timings, parameter
shifts, spectral diagnostics and comparisons to the tight CLASS run.

| Chemistry | Host ms | Transfer and preparation ms | Perturbations ms | Projection ms | Serial sum ms |
|---|---:|---:|---:|---:|---:|
| Original Kvaerno3 | 301.7 | 25.5 | 164.0 | 68.2 | 559.4 |
| Rodas5P throughout | 228.0 | 29.7 | 175.5 | 69.2 | 502.3 |
| Rodas5P for hydrogen | 231.2 | 26.3 | 165.5 | 68.4 | 491.4 |

Hydrogen-only Rodas5P was faster than Kvaerno3 for every timed group
on the host and for the serial sum. The median paired ratios were 1.299
and 1.131. Sorting the paired ratios puts the 10th and 90th percentiles
at 1.177 and 1.460 for the host, 1.073 and 1.223 for the sum. The
few milliseconds gained on the host by switching helium are small next
to the derivative discrepancies above. The hydrogen-only variant
preserves the helium solver. A queued sampler overlaps these stages,
so the change in throughput must be measured separately.

| Difference relative to Kvaerno3 | Centered RMS of total log likelihood | Maximum absolute difference | Changed SimAll scores |
|---|---:|---:|---:|
| Rodas5P throughout | 0.002685 | 0.009656 | 3 / 1,152 |
| Rodas5P for hydrogen | 0.002389 | 0.012114 | 4 / 1,152 |

The maximum absolute changes in TT, TE and EE bandpower from switching
hydrogen alone were 0.05622, 0.001764 and 0.000450 square microkelvin.
The largest paired importance estimate of a mean shift over all 27
parameters was 0.000173 posterior standard deviations or less. For
$n_s$ the shift was $-0.000070$ with estimated error $0.000077$ in these
units. The centered log likelihood RMS relative to the tight CLASS
run changed from 0.07136 to 0.07149. This indicates that changing the
hydrogen integrator has a small effect compared with the remaining
difference between the two theory pipelines. These paired estimates
use a single bank of draws and cannot establish convergence of a new
Markov chain.



An independent Cobaya process with the same clipy implementation
rescored all 3,456 spectra. The maximum absolute component difference
was $5.69\times 10^{-12}$ or less. The private archive includes
the input bank, three independent reference geometries and the
reproduction command. Re-extracting all three parts verified 234
manifest entries and reproduced the comparison JSON byte for byte.

| Archive | MB | SHA-256 |
|---|---:|---|
| [Part 1](https://drive.google.com/file/d/1wsoO6xPAH05q3dt1gfpkaHy79Nj1SKws/view) | 89.29 | `5ef0f42173e3dc2a2e157a40dcf9f7d298ea401aa8444113520d38599d56a0d6` |
| [Part 2](https://drive.google.com/file/d/1zo-dFhP6n0Mn4SkeP_xP6KiiYtFYm4qv/view) | 89.00 | `33bc93287243b278fa0c42b996e6d53eb5539de176c2d1370e9f1ec6cd691ebe` |
| [Part 3](https://drive.google.com/file/d/1uHvIhuiyKpGVKaQHrHDPWOPn8odnUssR/view) | 89.04 | `9f52248712d6c83820aa57fbc8db755a5b1080306f4692e96f275e066f4fcfc0` |
