# Does direct differentiation pay off for Planck HMC?

2026-12-13 · [Methods and equations](METHOD.md) · [Reproduction](README.md) · [Timing records](timing.json) · [Summary](measurements.json)

**The sampler runs, but a speedup for joint inference remains unproven.** On one L4, a warm evaluation with gradients for two parallel 27-dimensional chains took 89.37 seconds, equivalent to 4.63 forward evaluations. One fixed two-step HMC round took 9.14 times as long as a joint random-walk round. To win on effective samples per second in long runs, HMC would need to produce more than 9.14 times as many effective samples per proposal. The ratio of weighted squared displacement per second in the six cosmological parameters was 0.94 in this short run. The methods were close on this measure. Measuring ESS requires longer chains.

![Cost of direct differentiation and conditional sampling efficiency at fixed spectra](hmc.png)

## Full 27-dimensional experiment

At every point we solve the flat ΛCDM background, thermal history, perturbations, transfer functions, and lensed CMB spectra. Both methods share the same fixed initial positions, 27 parameters, priors, coordinate transforms, and whitening matrix. Both use Planck 2018 Plik TTTEEE, Commander TT, and the original SimAll EE without lensing reconstruction. We combine ABCMB forward-mode and clipy reverse-mode differentiation. BlackJAX velocity Verlet components generate proposals, reusing the initial force from the previous round. Each new position requires fresh spectra. No neural network or surrogate likelihood enters this calculation.

One **round** makes one proposal per chain and records each resulting state after acceptance or rejection. One **evaluation** computes one new position per chain. Each HMC round uses two evaluations, each random-walk round one. The table reports device-synchronized warm means in seconds over 8 evaluations per method. First calls are reported separately. Python synchronizes and records stages. We did not compile the full cosmological chain into a single `scan`.

| Path | Background and thermal history | Perturbations | Spectra and lensing | Likelihood and priors | Derivative contraction | Total |
|---|---:|---:|---:|---:|---:|---:|
| Forward only | 3.047 | 14.571 | 1.698 | 0.0052 | 0.00000 | 19.32 |
| Forward and gradient | 4.325 | 81.109 | 3.925 | 0.0095 | 0.00029 | 89.37 |

Perturbations accounted for **90.8%** of the evaluation with gradients and **95.0%** of the extra cost of differentiation. Even eliminating all other costs would cap the speedup at 1.10× with perturbations unchanged. The Schur code already reuses factors across iterations within a time step. A natural next test was to differentiate the converged implicit equations directly and compare runtime and residuals with differentiation through each iteration. The derivative after a finite number of iterations can differ from that of the converged equations. That experiment was still pending at the time of this run. See the [subsequent results](implicit/RESULTS.md).

| Sampler | Rounds | Accepted | Mean acceptance probability | Seconds/round | Proposals/min across two chains | Peak MiB | Mean device utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-step HMC | 4 | 6/8 | 0.747 | 179.61 | 0.668 | 8,826 | 97.2% |
| Joint random walk | 8 | 2/16 | 0.376 | 19.64 | 6.110 | 8,826 | 90.1% |

The maximum absolute HMC energy difference was 0.993, with 0 divergences under a threshold of 1000 for an energy increase. Round timings include sampler work, stage synchronization, and timing instrumentation. They exclude array writes at the end of the round. Outer operations in the first round may include small compilations. XLA events during warm evaluation stages totaled 0.000 seconds.

### Startup and device

- NVIDIA L4, 23,034 MiB, driver 580.82.07. FP64, JAX 0.8.1, BlackJAX 1.3, [solver revision](https://github.com/irosphis/ABCMB/tree/8e66eb0e109fcee9f261669cfa86a1fbb110f5cb), and [clipy revision](https://github.com/CobayaSampler/clipy/tree/4260853bbc6a6e998896ef2b22b48161209562c5). The run script checks that every evaluation stage returns arrays on this GPU. Metric eigendecomposition and some initialization use NumPy.
- Structural preparation took 95.15 seconds. The first evaluation with gradients took 823.34 seconds, including 643.00 seconds of backend compilation events. The perturbation stage took 601.05 seconds in total. Metric preparation took 21.42 seconds. The first ordinary forward evaluation took 314.44 seconds, including 266.76 seconds of backend compilation events. Both paths initialized sequentially in the same process.
- The interval from structural preparation through the final round lasted 37.45 minutes, including cold starts for both paths, sampling, and six pairs of central differences. Installation and data preparation are excluded. Time to convergence of the full posterior remains unknown.
- Once-per-second `nvidia-smi` readings peaked at 8,826 MiB for the entire GPU. Usage had already reached 8,780 MiB during the first spectrum projection with gradients and the process retained that memory. The JAX allocator reported peak active usage of 3,057.0 MiB. These measures cover different allocations. A shared process prevents attributing separate peaks to forward and gradient paths. Device utilization measures only the fraction of the sampling window with kernel activity.

## Movement in short chains

For each generated proposal we integrate out the acceptance draw. The measure is $\alpha\sum_i[(x_i'-x_i)/s_i]^2$ with [preset scales](jumps.json) $s_i$. We also compute the 27-dimensional distance in whitened coordinates. At the midpoint of each two-step trajectory we recover the final momentum of a one-step trajectory by averaging adjacent half-step momenta and recompute acceptance using the energy including lowE. The [reconstruction script](jumps.py) checks displacements, two-step acceptance ratios, and random-walk acceptance ratios.

| Proposal | Mean acceptance probability | Weighted squared distance in 27 whitened coordinates | Weighted squared distance in six cosmological parameters | Cosmological distance measure per new solve |
|---|---:|---:|---:|---:|
| HMC first step only | 0.881 | 10.302 | 2.858 | 2.858 |
| Two-step HMC | 0.747 | 31.895 | 8.892 | 4.446 |
| Random walk | 0.376 | 2.271 | 1.033 | 1.033 |

The first row reuses the starting points and momenta of the two-step trajectories. We ran no separate one-step chain. The ratio of six-dimensional weighted squared distance per second for two-step HMC relative to random walk was 0.94. This depends on initial positions, scales, momenta, and the length of the short chains. Long-range autocorrelation and ESS/s remain unmeasured.

### Potential gains from cheaper gradients

A future fixed trajectory driven by a cheap deterministic approximate force would still need an endpoint evaluation using ABCMB and the original likelihood for acceptance. With the initial target cached and force cost $t_g$ per new position, the ideal two-step cost would be about $2t_g+19.32$ seconds before scheduling overhead. To fit a round into the budget of two direct forward solves, the force would have to cost at most 9.66 seconds per step while maintaining adequate acceptance and movement. Frozen local derivatives are one possible approximation. This is a cost target for future work. The measured chains did not use it.

## Gradients and correction

At the two starting points, the largest difference between ordinary forward values and those returned with gradients was 9.25e-09 after normalization by each spectrum's absolute peak. The maximum absolute difference in the sum of the three Planck log likelihoods was 1.1e-06. This checks agreement between two paths in the same solver. Independent accuracy comparisons with CAMB or CLASS require separate runs.

1. In a CPU test with 38 wavenumbers and maximum multipole 64, propagating four directions in the first two stages gave elementwise identical lensed spectra and six derivative columns to propagating six directions throughout. Both variants passed shape tracing on the 601-wavenumber grid. The GPU ran the four-plus-two variant.
2. The [likelihood check](score-check.json) perturbed inputs at both starting points along six saved spectrum derivatives and 21 nuisance directions. Steps were 0.04, 0.004, and 0.0004 times the parameter scales. Maximum absolute derivative differences were 1.39×10⁻⁵ for Plik, 3.64×10⁻⁷ for Commander, and 3.27×10⁻⁸ for the prior. The input spectrum directions were fixed for this test.
3. The **full solver check** recomputed a positive and negative perturbation for each of six parameters at the first starting point. The four spectrum columns give the L² norm of the derivative difference divided by the norm of the finite-difference derivative. The next three columns use smooth log target derivatives multiplied by the preset parameter scales. The last column gives the raw difference in lowE log likelihood between endpoints without dividing by step size.

| Parameter | Half-step | TT | EE | BB | TE | Automatic differentiation | Central difference | Difference | lowE jump |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| omega_b | 1e-05 | 3.1% | 0.00812% | 0.012% | 0.453% | -0.155211 | -0.154555 | -0.00065588 | 0.0143251 |
| omega_c | 5e-05 | 0.209% | 0.0128% | 0.00408% | 1.08% | 1.5556 | 1.55599 | -0.00039046 | -0.00831488 |
| h | 0.00025 | 0.00636% | 0.001% | 0.00153% | 0.0219% | 0.794498 | 0.794547 | -4.83802e-05 | 0 |
| tau | 0.0002 | 0.00978% | 0.000229% | 0.000857% | 0.000372% | 3.58551 | 3.58578 | -0.000270321 | -0.0215518 |
| ln1e10As | 0.0004 | 3.48e-06% | 2.67e-06% | 1.07e-05% | 3.36e-06% | -3.37334 | -3.37364 | 0.000296191 | -0.0110979 |
| ns | 0.0001 | 5.08e-06% | 4.38e-06% | 1.11e-06% | 5.83e-06% | -0.203903 | -0.20391 | 7.08995e-06 | 0.0110979 |

For the vector of six scaled smooth derivatives, the L² norm of the difference between automatic differentiation and central differences was **0.0165%** of the central-difference norm. Baryon density had the largest individual relative difference, about 0.42%. This check covers one point and one step size per parameter. Spectrum derivative errors vary across spectra and directions.

The [multipole breakdown](projection.json) shows a 3.10% discrepancy in the TT derivative with respect to baryon density when measured in $C_\ell$. Multipoles ℓ < 30 account for 99.996% of the squared difference, with the largest absolute difference at ℓ = 2. Weighting by $D_\ell$ gives a relative L² difference of 0.0828%. The two numbers weight the same derivative discrepancy differently. Neither measures forward spectrum error.

The [projection script](project_fd.py) contracts the spectrum gradient of the smooth likelihood at the same reference point with both automatic and finite-difference spectrum derivatives. For baryon density the difference in this contribution is −0.000657, split into +0.000137 for ℓ < 30 and −0.000794 for ℓ ≥ 30. Substituting finite-difference spectrum derivatives into the reference gradient differs from directly differencing the full smooth log target by about +0.000001. High multipoles matter more after likelihood weighting. Correcting the quadrupole derivative alone may leave a discrepancy. These measurements do not separate effects from tabulation, integration, and finite step size.

### Does the original lowE change decisions?

SimAll had zero directional derivative for changes to low-multipole EE at both starting positions. Increasing EE at these multipoles by just 0.01% changed the log likelihood by −0.00305 at one point. We therefore generate trajectories from the smooth terms and include the original lowE in the acceptance ratio at both endpoints.

[CPU replay](replay.json) recomputed clipy, transforms, momenta, energy differences, and decisions from saved candidate spectra and derivatives. All 24 decisions matched with a maximum absolute acceptance probability difference of 3.1e-12. Holding each observed start, proposal, and random draw fixed, removing lowE would change 2 HMC and 0 random-walk decisions. The largest change in acceptance probability was 0.370. This check shares clipy and saved ABCMB outputs.

The [analytic target test](kernel.json) used a discontinuous two-dimensional distribution with probability 0.8 in one half-plane. Across 8 chains retaining 10,240 steps each, the observed probability was 0.80081, the reversal error was 1.11×10⁻¹⁶, and the numerical Jacobian determinant was 1.0000000000000007.

## Conditional comparison for 21 nuisance parameters at fixed cosmology

Both methods used the same fixed lensed spectra on an AMD EPYC 9V74 with a 4-core container quota and JAX CPU double precision. Each ran four chains of 4096 steps, discarding the first 1024 steps per chain. HMC used four steps of size 0.37. The methods shared local curvature and starting positions. Each compiled block ran 128 rounds, and ESS/s uses the time for 24 retained blocks. Another compilation competed for CPU during the first random-walk run. We used an isolated rerun with the same seed for timing and checked the decisions and trajectories.

| Method | Acceptance | Max rank-normalized R-hat | Min bulk ESS | Median bulk ESS | Min tail ESS | Retained time (s) | Median bulk ESS/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| HMC | 86.46% | 1.0049 | 782.4 | 6176.7 | 846.4 | 272.31 | 22.68 |
| Random walk | 20.17% | 1.1883 | 16.8 | 112.0 | 16.5 | 53.42 | 2.10 |

The [per-parameter diagnostics](conditioned.json) give a median bulk ESS/s for HMC about 10.8 times that for random walk. The slowest random-walk parameter, `ksz_norm`, had not converged, so the ratio is provisional. Conditional sampling avoids recomputing spectra at each step. The full 27-dimensional problem still lacks reliable cosmological ESS/s, posterior intervals, and parameter shifts relative to a reference chain.
