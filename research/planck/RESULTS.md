# First measurements on the ABCMB research branch

2026-12-12 · NVIDIA L4 23,034 MiB · Driver 580.82.07 · JAX 0.8.1 · FP64

We used [irosphis/ABCMB at 0f86ca9](https://github.com/irosphis/ABCMB/tree/0f86ca9b3ccd3b1509bbbca08c69c78bc9bb03ca) to study scheduling, solver changes, and proposal distributions separately. Experimental options remain off by default. See the [source code](https://github.com/irosphis/ABCMB/tree/research-linear-scan/research/planck), [methods and assumptions](METHODS.md), and [reproduction commands](README.md). The run archives referenced below are stored separately. The repository omits raw data and full trajectories.

## Decisions

- Keep the outer JIT interface. We compiled the full two-chain GPU loop including ABCMB, Planck, cache updates, and Metropolis decisions. State stayed on the device across blocks. Switching to `scan` alone reduced warm runtime by only 0.53% and added 5.1 seconds to this short run including compilation.
- Use chord iteration in groups of 101 wavenumbers as the next baseline. The warm mean was 24.75 seconds per round, compared with 35.27 seconds for explicit coefficient matrices.
- Keep the fixed joint proposal as an experimental option. A higher acceptance rate can hide slow movement along correlated directions. The worst R̂ across four conditional chains fell from 2.05 to 1.10, still above 1.01.
- Five rounds of two chains cannot support publishable ΛCDM constraints. A corner plot or interval estimate from this run would be misleading.

![Adaptive step counts by wavenumber and wall time per two-chain round](performance.png)

## 1. Two chains with Planck data

We used flat ΛCDM with 6 cosmological and 21 nuisance parameters, 601 physical wavenumbers, and a maximum ℓ of 2508. Each chain made one cosmology proposal and four nuisance proposals per round. ABCMB solved the equations numerically and lensed the temperature and polarization spectra. The likelihood combined full Plik TTTEEE, Commander TT, and the discrete SimAll EE lookup, without lensing reconstruction. Blocked random-walk MH generated proposals and BlackJAX 1.3 handled acceptance. This required no lowE derivatives. We ran neither HMC nor NUTS in this experiment.

| GPU and method | Preparation (s) | First block (s) | XLA within first block (s) | Warm seconds/round | Cosmology proposals/min | Peak warm memory (MiB) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Python loop | 83.7 | 356.2 | 266.4 | 32.13 | 3.73 | 2,404 | 568.4 |
| A · scan | 81.9 | 363.7 | 273.7 | 31.96 | 3.75 | 2,406 | 573.5 |
| B · Grouped scan | 84.2 | 344.0 | 268.7 | 24.75 | 4.85 | 1,382 | 527.2 |
| B · Grouped matrix iteration | 85.3 | 242.0 | 146.8 | 35.27 | 3.40 | 1,382 | 468.3 |

Two separate L4 instances each ran one pair of experiments. GPU A compared Python scheduling with `scan`. GPU B compared grouped baseline stages with grouped matrix iteration plus Jacobian compression. Cross-device comparisons are indicative only. Each configuration had a separate process and compilation cache. The first block included initialization, 1 round, and XLA compilation. The next two synchronized blocks each contained 2 rounds, giving only 4 warm rounds per mean. Totals include preparation and all three blocks, excluding installation, model construction, data loading, disk writes, and replay. No warm block recompiled. Throughput includes rejected cosmology proposals. Whole-device memory readings at one-second intervals may miss transient peaks.

We sampled 61 physical wavenumbers with the original chord iteration. The slowest sampled mode required 869 steps. With 101 wavenumbers per group, the sampled maxima were 514, 596, 530, 581, 749, and 869. Estimating parallel work from these maxima gives a drop from 522,269 to 387,739 mode steps, or 25.8%, including five padding positions.

Across GPUs A and B, grouping the original method changed warm runtime by -22.6% and observed peak warm memory by -42.6%. On GPU B alone, the matrix and compression changes increased warm runtime by +42.5%. Shorter initial compilation saved the matrix version about 59 seconds overall in this five-round test. On GPU A, the GPU was busy for 95.5% of warm block time with Python and 95.8% with `scan`. These figures do not measure FP64 arithmetic utilization.

## 2. Numerical agreement

On GPU A, both execution methods produced identical results for all 50 acceptance decisions and all 27 state coordinates. The maximum absolute difference in total log likelihood was 0.0000968, mostly from Plik. At overlapping points from an earlier four-point outer JIT run, agreement with `scan` was within 0.00000914.

We compared 12 sets of spectra at identical inputs covering initialization and five rounds of slow proposals for two chains. Each spectral error is the maximum absolute difference divided by the absolute peak of its reference spectrum over ℓ ≥ 2. This avoids division at TE zero crossings. Log likelihood comparisons include initialization and both slow and fast proposals.

| Comparison | TT | TE | EE | BB | φφ | Max absolute TE difference (μK²) | Max absolute Δlog L | Decisions differing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · scan vs. Python | 3.28e-08 | 3.32e-08 | 1.02e-09 | 1.11e-08 | 3e-10 | 9.09e-08 | 9.68e-05 | 0/50 |
| B · Grouped vs. A · Full batch | 9.45e-11 | 1.8e-09 | 1e-09 | 1.1e-08 | 6.54e-11 | 5.01e-09 | 0.000437 | 0/50 |
| B · Matrix vs. original iteration | 1.17e-10 | 1.99e-09 | 1.05e-09 | 7.79e-09 | 2.96e-10 | 5.5e-09 | 0.000214 | 0/50 |
| B · Matrix vs. A · Full batch | 1.24e-10 | 1.31e-09 | 1.07e-09 | 9.95e-09 | 2.97e-10 | 3.63e-09 | 0.000422 | 0/50 |

CPU replay used the same clipy version, GPU candidate spectra, regenerated random numbers, and an independent log-uniform test. All four configurations matched 50/50 decisions with zero position error and a maximum absolute component log likelihood difference of 4.77e-12. Each accepted only 2/10 cosmology and 1/40 nuisance proposals. Replay checks acceptance, packing, and cache updates. Shared clipy code and physical modeling remain unchecked by this comparison. Differences from the official check values at likelihood initialization were approximately 4.01×10⁻⁶, 1.03×10⁻⁶, and −4.18×10⁻⁸, respectively. We did not rerun an independent CAMB or CLASS posterior.

## 3. Cost of one integration step

We fixed the physical background, 101 wavenumbers, and 2 cosmologies. We alternated measurements on the same L4 using 4 time and step-size pairs and deterministic test vectors. Each timed batch ran 16 consecutive steps before synchronization. We report the median per-step time across 8 batches. One step here means one Kvaerno5 attempt. A sampling round includes many such attempts.

| Step implementation | First call with compilation (s) | Warm median (ms) | Max relative L² difference in final state |
|---|---:|---:|---:|
| Original chord iteration | 160.20 | 5.134 | Reference |
| Jacobian compression only | 153.43 | 5.063 | 0 |
| Compression and explicit matrices with chord iteration | 50.66 | 8.116 | 4.85×10⁻¹⁶ |
| Compression and direct stage solves | 134.35 | 11.543 | 5.04×10⁻¹⁶ |

Compression reduces the number of derivative directions from 103 to 28, about 73%. The implementation still reconstructs a 103×103 array and retains preconditioning, chord iterations, and adaptive stepping. The microbenchmark saved only about 1.4%. For each of two `vmap` axis orders, we checked 4040 sets of nodes. The maximum difference between compressed and full Jacobians was 0 in both cases, and the maximum scaled linearity residual was 5.88×10⁻¹⁶. We also checked 64 points on CPU spanning both sides of the RSA switch.

For a given background the perturbations are linear, but the stage coefficients vary with time. The matrix method constructs five sets of coefficients per step. Direct solves also require five sets of structured inverses. Coefficients alone have a logical size of 5×101×2×103²×8 bytes, or 81.8 MiB. XLA may fuse or recompute some results, so this size cannot measure actual device memory traffic. The savings from fewer evaluations of the physical right-hand side did not cover the added cost. A useful next step is to avoid materializing and repeatedly accessing dense high-multipole coefficients, then profile kernels to separate memory traffic from inversion costs.

With the same matrix method, 101 wavenumbers, and ln a = −7, a step took 5.05, 8.11, and 16.65 ms for batches of 1, 2, and 4 distinct cosmologies. Per point, the times were 5.05, 4.06, and 4.16 ms. Throughput at four points was about 2.5% below that at two points. This test covers the integration step alone. Only the two-chain case ran the full Planck target.

## 4. Gradients and time integration

We checked forward derivatives in six cosmological directions using unlensed TT, TE, and EE for 19 wavenumbers and ℓ = 2…64. Relative to the baseline, the maximum relative L² differences in spectra and derivatives were 1.88×10⁻⁸ and 1.22×10⁻⁶ for the matrix path, and 6.20×10⁻⁸ and 1.31×10⁻⁶ for direct solves. The matrix test used groups of 7 wavenumbers on the small grid. Direct solves ran ungrouped.

Across 61 sampled wavenumbers, the maximum final-state differences from the original stages were 6.39×10⁻⁹ for the matrix method and 2.63×10⁻⁵ for direct solves. At three points with large direct-solve deviations, progressively tightening both relative and absolute tolerances gave maxima of 2.63×10⁻⁵, 2.03×10⁻⁶, and 6.17×10⁻⁷. Direct solves change the iteration residual and adaptive step selection. Algebraic equivalence does not guarantee bitwise agreement.

We compared automatic differentiation on the baseline uniform time grid with central differences. Each cell gives the larger relative L² error in percent across two finite-difference step sizes. Both versions used the same finite differences. The restored columns include the derivative of the start of the grid.

| Direction | Baseline TT | Restored TT | Baseline TE | Restored TE | Baseline EE | Restored EE |
|---|---:|---:|---:|---:|---:|---:|
| omega_b | 4.33 | 2.765 | 4.606 | 0.3675 | 0.005444 | 0.003786 |
| omega_cdm | 0.3318 | 0.1175 | 0.3914 | 0.02488 | 0.0005742 | 0.001115 |
| h | 0.002937 | 0.002937 | 0.2325 | 0.2325 | 1.662 | 1.662 |
| tau_reion | 0.106 | 0.106 | 0.002423 | 0.002423 | 0.002513 | 0.002513 |
| logAs | 1.567e-07 | 1.567e-07 | 1.947e-06 | 1.947e-06 | 1.611e-06 | 1.611e-06 |
| n_s | 3.971e-06 | 3.971e-06 | 7.998e-06 | 7.998e-06 | 7.99e-06 | 7.99e-06 |

At an ω_b step of 0.00002, the default TE derivative differed from central differences by 4.606%. Disabling RSA gave 4.606%. Tightening both perturbation tolerances by a factor of 16 gave 5.839%. Restoring the previously suppressed derivative of the uniform grid start reduced the discrepancy to 0.368%. ABCMB's built-in grid with denser sampling around recombination gave 0.141%. That comparison changed both the number and location of nodes.

With the experimental switch on, the maximum relative L² difference in forward spectra from the baseline was 0 across the six directions. A separate implementation added the grid motion only to the tangent. The maximum relative L² difference in ω_b derivatives between the two implementations was 0. After restoration, the largest remaining discrepancy was 2.765% for TT with respect to ω_b. The EE derivative with respect to h still differed by 1.66%. The switch improves some discrete derivatives. Physical gradient convergence remains unproven, and the switch stays off by default.

## 5. Changing only nuisance proposals

We held one set of ABCMB spectra and the corresponding cosmology fixed on CPU, then ran three symmetric MH proposals for the 21 nuisance parameters. Each method used four chains of 4096 steps. Removing the first 1024 steps per chain left 12,288 states per method. All chains started at the same point and the three methods shared the same draws. The two new proposals had identical expected squared local distance, 2.38². Local curvature shaped only the proposals. The original three likelihoods and all priors determined acceptance.

| Proposal | Acceptance | Max R̂ | Median bulk ESS | Min bulk ESS | Min tail ESS |
|---|---:|---:|---:|---:|---:|
| Original diagonal | 15.75% | 2.049 | 16.2 | 5.3 | 12.6 |
| Rescaled diagonal | 26.74% | 2.222 | 17.3 | 5.1 | 11.1 |
| Fixed joint matrix | 20.13% | 1.100 | 144.6 | 32.2 | 88.4 |

Reducing the step size alone produced the highest acceptance rate and the worst between-chain diagnostic. The joint matrix let correlated parameters move together, improving exploration of this conditional distribution. About 20% of proposals still fell outside the prior bounds. The point-source amplitude `ps_A_100_100` had the highest R̂. The chains failed the convergence criterion. The roughly 9-fold difference in median ESS cannot establish a 9-fold end-to-end speedup.

After integrating the fixed matrix into the full loop, we replayed five rounds of GPU cosmology candidate spectra on CPU. All slow proposals matched. The original and modified versions accepted 1/40 and 6/40 nuisance proposals respectively. Both accepted 2/10 cosmology proposals. All 50 decisions in each version agreed with an independent log-space comparison. Long chains with varying cosmology have yet to test the modified proposal.

## 6. Scope and reproducibility

- See [4c1822d](https://github.com/irosphis/ABCMB/commit/4c1822dd23fdcc0d242e0b91c556e2bac1f5ecbc) for the solver and tests, [452a92d](https://github.com/irosphis/ABCMB/commit/452a92d1456e67f8eef1a9fe1c927b226c6d7776) for blocked sampling and conditional experiments, and [292d252](https://github.com/irosphis/ABCMB/commit/292d252b4536da30ba7b25edadb59397eb40e764) for the optional grid derivative. The final test run had 21 passes and 5 deprecation warnings.
- L4 measurements used the original archived scripts. The research branch entry point adds safety checks, file management, and the optional proposal matrix. We replayed this version step by step on CPU with actual GPU spectra. We did not repeat the GPU timing. Both L4 runs predate the grid derivative switch.
- This report and the archived JSON summarize the two runs. The original solver generates 601 default wavenumbers. Grouping pads the solve only and removes the 5 extra positions before integration.
- Next, compare full and grouped batches on the same device and trajectory with alternating run order. Then compare effective samples per second for fixed correlated and diagonal proposals in longer joint chains. These measurements guide the next engineering baseline. Scientific accuracy and efficiency relative to CPU inference remain open questions.
