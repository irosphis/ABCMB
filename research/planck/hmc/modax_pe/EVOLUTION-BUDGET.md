# Lowering the ABCMB perturbation cost at a fixed Planck data vector

[Optical profiles](../projection/COMPACT.md) · [RMS scaling](source_control.py) · [Mode budgets](mode_budget.py) · [Device replay](primary_replay.py) · [Measurements](optics-t4.json)

## What one integration does

A thread integrates one Fourier mode of one physical cosmology. In the
16-position batch the standard grid produces 3,200 independent trajectories.
The compact three-phase system has 100, 34 and 7 evolving state entries.
A fourth integration interval separates free-streaming approximations within
the first system. Wavenumbers, times and event boundaries are independent
of the sampler's parallel-chain schedule. The physical history crosses
kernel boundaries in double precision. The SSS setting performs the three
adaptive systems in single precision, including the stage solves.

An embedded Rosenbrock step controls a norm of the local truncation error.
For an error $e_i$ and scales $a,r$, the normalized contribution has the form

$$
q_i=\frac{w_i e_i}{a+r\max(|y_i|,|y_i'|)} .
$$

The comparison keeps the modax 0.9.0 Rodas5P method. Its diagonal
error weights change the accepted time grid even with an identical
right-hand side. The equations are homogeneous and linear in the
perturbation state at fixed background. Scaling the entire state and
its local errors by $s=0.01$ changes the physical absolute tolerance
from $10^{-6}$ to $10^{-4}$ while retaining $r=10^{-4}$. The final
history is divided by $s$. This argument would require revision for
a model with an additive, state-independent forcing term.

### Transferring the DISCO source criterion

The [CMB weighting recipe](https://github.com/cosmo-sims/DISCO-CMB/blob/v1.1.0/src/discocmb/sources/_component.py)
uses $p=\min(10^4,\max(1,1/k))$ for the two polarization moments.
ABCMB encodes velocities as divergences and writes the temperature
quadrupole as $2\sigma_\gamma$. We assign weights $4/(3k)$ to
the two radiation velocity divergences, $2p$ to $\sigma_\gamma$,
and $\sqrt{2}p/6$ to each of $G_0$ and $G_2$. The last choice
bounds the error of $(G_0+G_2)/6$ by Cauchy-Schwarz and fits a
diagonal metric. The massless-neutrino shear has weight 2. The
massive-neutrino bins remain in the RHS, including their gravity.
Their errors do not separately drive the early RMS criterion. Above
ABCMB's matter-only boundary, the radiation block receives weight
0.01. The later fluid states retain unit weights.

This matches the intended relative emphasis in the absolute-error
regime. It cannot exactly reproduce an error norm in a different
state basis. In particular, the late-time radiation threshold follows
the ABCMB grid. No switch derivative is assumed to be zero. These
are value kernels and make no claim about differentiability at events.

## Separating two ways to reduce work

Use the same 1,152 retained positions, a shared background per position,
the banded optical profile and a balanced four-way launch order. Each
row below is a separate physical integration. The first 12 groups enter
the accuracy estimates but are excluded from the average timings.
“Prefix” permits larger adaptive steps before the first physical save.
The control caps steps at 0.03 in log scale factor throughout. The
two changes have a large interaction.

| Rule | Trials per mode | Rejections per mode | Evolution ms / 16 | RMS vs control | Max absolute score change | SimAll changes |
|---|---:|---:|---:|---:|---:|---:|
| Control | 535.65 | 23.47 | 315.0 | 0 | 0 | 0 |
| Prefix | 430.95 | 28.47 | 245.5 | 0.1980 | 0.8293 | 20 |
| Source weights | 446.81 | 13.77 | 285.6 | 0.00543 | 0.01875 | 5 |
| Both | 316.23 | 19.36 | 195.2 | 2.1087 | 10.7811 | 480 |

The prefix saves about 105 trials in the first interval alone. That
interval precedes the first output but propagates the initial conditions
to every later time. With both changes, the destination importance
weights retain a Kish fraction of just 0.0348 relative to the original
sample. Large heterogeneity invalidates a precise estimate of the
impact on parameter means. Both prefix variants remain replay controls.
The source criterion alone saves most of its steps in the fluid and
streaming intervals. Its largest estimated six-parameter shift from
control is $-0.00087\pm0.00018$ posterior standard deviations in
$n_s$ on this sample. It is the only new controller exposed to HMC.

## A smaller physical grid

DISCO-CMB uses 148 CMB modes plus 16 additional lensing modes in the
comparison. ABCMB offers a different representation, piecewise
Chebyshev interpolation in linear or logarithmic $k$. A diagnostic
cosine transform of two saved ABCMB skies showed high-order structure
in the last two intervals, particularly the high-$k$ polarization
channel. Reducing all five intervals proportionally would discard
structure there. We remove 12 nodes from each of the first three
intervals instead. No per-sky optimization, training or predicted
spectrum enters the sampler.

| ABCMB KSet | 1 | 2 | 3 | 4 | 5 | CMB nodes | Matter extension | Total ODE modes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 45 | 40 | 40 | 35 | 28 | 184 | 16 | 200 |
| Reduced | 33 | 28 | 28 | 35 | 28 | 148 | 16 | 164 |

Adjacent intervals share their endpoints. The total number of CMB
nodes is the sum of the five orders minus four. The reduced model
rebuilds the native ABCMB perturbation initial conditions and spline
tables on its own physical grid. No 200-mode history is synthesized.
Both models retain the full 2,496 transfer nodes. The comparison
requires exact equality of the wavenumbers from $0.02506885$ inverse
Mpc upwards and of the high-wave interpolation coefficients. The
two maps share thermal buffers, the radial tables, lensing geometry
and quintic primary weights. The reduction retains ABCMB's original
wavenumber limits and tail. Only the count agrees with DISCO.

To reproduce the two-by-two mode and source-control replay, use
`--mode-replay` with the same positions as the
[optical commands](RUN.md#compact-projection-profiles).


## Same-allocation T4 cross

All four arms share the same CPU inputs and the same angular
schedule. Each arm receives all 72 groups of 16 positions. For the
timings below we drop the first 12 groups, then use synchronized
means over the remaining 60 groups. Score differences use all 1,152
positions. The last column compares to the tighter CLASS replay.

| ODE schedule | Early trials per mode | ODE ms | Projection + score ms | Sum ms | Centered RMS |
|---|---:|---:|---:|---:|---:|
| Original, 200 | 259.84 | 328.25 | 94.27 | 422.52 | 0.05066 |
| Original, 164 | 253.88 | 279.41 | 92.41 | 371.82 | 0.05068 |
| Source weights, 200 | 253.56 | 296.73 | 96.35 | 393.08 | 0.05209 |
| Source weights, 164 | 248.48 | 254.36 | 88.91 | 343.27 | 0.05212 |

The last arm reduces time by 18.76% in this comparison. Relative to
the first arm, its change in total log likelihood has mean +0.00095,
centered RMS 0.00565, and maximum absolute value 0.02131 or less.
SimAll changes bins at 68 positions. On these stored inputs the largest
estimated mean change is in the tilt, -0.00084 ± 0.00019 posterior
standard deviations. The comparison to tighter CLASS gives its largest
estimated shift in the optical depth, -0.00747 ± 0.00172 standard
deviations. The paired weights condition on one finite source sample.

The last arm uses 254.36 ms for the ODE compared with 110.62 ms in
the separate conditional [DISCO measurement](DISCO.md). At equal
mode count this is still 2.30 times as long. In particular, the first
interval alone consumes about 248 of the 456 trials per mode in the
last arm. Its contribution to elapsed time depends on thread
divergence and the size of the active kinetic system. Counting
trials alone would miss both costs. A [growth and phase cap with a
five-channel observer](GROWTH-GUARD.md) directly addresses the early
step count and the volume of data written at the output times.

The four-arm job peaked at a sampled 4,859 MiB on one Tesla T4.
Time from the measurement program to the end of the replay was
370.07 s including shared compilation and preparation. The program
reused three SSS CUDA images. The first arm's first ODE and
projection calls took 12.94 and 34.18 s. The last arm reused the
compiled 164-mode projection. Its first calls took 4.41 and 0.11 s.
A separate Cobaya process checked all 4,608 rows using the same
clipy implementation. The largest absolute component discrepancy
was below $6\times10^{-12}$.

[Timing and accuracy figure](https://drive.google.com/file/d/1fwCdil8Ir7oEGEnnLvX1tI_ugUcagyZH/view) · [Resolution comparison](optical-resolution.json)
