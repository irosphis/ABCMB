# What separates ABCMB from DISCO on a Tesla T4?

[Combined T4 tests and CLASS accuracy](forward/COMBINED.md) · [Forward benchmark](forward/README.md) · [Perturbation solver](shared/README.md) · [Radial cache](projection/README.md) · [HMC comparison](projection/INTERIOR.md) · [Stage algebra](operator/README.md)

**The largest gap is already visible before sampling.** The matched
forward benchmark took 14.57 s in ABCMB and 0.0797 s in DISCO for two
cosmologies on the same T4. This is a factor of 183 at those settings.
The optimized pilot still takes 49.67 s for a two-chain HMC round.
These are different units of work. A [new comparison](forward/COMBINED.md)
measured 13.79 s per pair with shared stage factors, CPU background
and cached projection versus 14.61 s for the control on that device.
The shared method helps gradients more than pure forward calls.

## What the comparison establishes

The forward benchmark evaluated lensed spectra only. In separately
timed stages, background plus perturbations account for 79.1% of
the absolute gap and projection plus lensing for 20.9%. The ten
physical inputs match. DISCO was given ABCMB's derived reionization
redshift and skipped that inversion. The two programs use different
precision, grids, recombination and neutrino treatments and numerical
approximations. Rescoring identical nuisance parameters with the full
Planck target gave differences between -2.050 and +0.894 in log
likelihood. These runs establish neither equal accuracy nor a speed
ratio at fixed inference error.

The [DISCO kernel](https://github.com/cosmo-sims/DISCO-EB/blob/adb5458e68d74031578db55fc96005b789fc0e00/src/discoeb/solver/_kernel.py#L519-L547)
uses modax to advance a trajectory's adaptive time loop inside a GPU
kernel and share background quantities with the perturbation block.
It uses sparse operations, Rodas5P and single-precision evolution.
The published sampling workload also differs from the two-chain
BlackJAX pilot. The [workload comparison](moments/README.md) and
[matched timing methodology](forward/README.md) keep these separate.

The ABCMB control advances groups of modes through Diffrax Kvaerno5.
JAX compiles the loop, but many reductions, solves, operations on
state arrays and saves remain separate device programs. A [device
trace](forward/profile.json) of one perturbation pair had 542,184
timed events, 46.1% below five microseconds. Their union covered 88.2%
of the time span. Eliminating idle gaps alone cannot account for the
difference. A fused implementation can also change how many operations
and global memory transfers are required.

## What changed in this fork

| Experiment | Control | Variant | Scope |
|---|---:|---:|---|
| [Compact histories](moments/README.md) | 1409 MiB | 635 MiB | JAX peak through first perturbation call |
| [FP32 Schur algebra](precision/README.md) | 8.219 s | 6.737 s | Forward perturbations per pair |
| [CPU background](forward/README.md) | 14.955 s | 11.666 s | Forward spectra per pair |
| [Shared implicit stages](shared/README.md) | 32.273 s | 27.391 s | Full gradient per pair |
| [Six-part FP64 cache](projection/README.md#bounded-allocations-for-fp64) | 6.220 s | 2.287 s | Spectrum stage with derivatives |
| [Six-part FP32 cache](projection/README.md#bounded-allocations-for-fp64) | 6.220 s | 2.030 s | Spectrum stage with derivatives |
| [FP32 interior forces](projection/INTERIOR.md) | 54.74 s | 49.67 s | Complete two-chain HMC round |

Rows come from separate controls. Multiplying these gains would count
some work twice. The FP32 options select explicit arithmetic boundaries.
A global FP32 cast underflows physical constants in the current units.
The FP64 cache alone achieves most of the spectrum-stage improvement.

![Costs per pair and per HMC round](projection/cost.png)

The paired pilot uses the full Plik TTTEEE, Commander TT and original
SimAll EE likelihoods. Lensing reconstruction is off. Both variants
use the shared implicit solver, six physical derivatives and 21 nuisance
parameters. In a round each chain makes one two-step proposal, followed
by one Metropolis decision. The old endpoint is cached. Each round
therefore requires two new batched gradient evaluations, four physical
points in total. Only the intermediate force uses the new radial table.
Both endpoint energies and forces use native projection. SimAll contributes
to both endpoint energies and is excluded from the force.

The reported round times include the HMC operations and synchronized
stage calls. The additional cache build and first differentiated call
cost 53.09 s. The pilot saved about 5.08 s per round after startup.
Two rounds per variant demonstrate execution and permit replay of
the decisions. They cannot establish ESS, parameter constraints,
convergence or a speedup to a fixed posterior uncertainty.

## Remaining work in ABCMB

1. **Reduce repeated work in early perturbations.** The cached HMC
   round still spends 33.47 s on perturbations. The [accepted-stage
   census](operator/README.md) has 52.39% of stages in the 100-row
   regime. The seven-row late-time prototype accelerated one
   differentiated CPU step by 4.15 times. It covers 16.03% of accepted
   stages and its controller estimate needs trajectory-level checks.
   A GPU implementation needs a way to group compatible modes, handle
   stages that cross switches, and keep the sparse RHS, factorization
   and time iteration together without materializing full Jacobians.
2. **Separate the lensing recurrence from radial projection.** The
   six-part FP32 split still spends 0.309 s per pair in the spline
   and lensing code. That exceeds the measured entire DISCO forward
   pair. The geometry-only angular recurrence is a candidate for reuse.
   Its memory and derivative costs remain unmeasured.
3. **Compare at fixed accuracy.** The [ten-point comparison](forward/COMBINED.md)
   now includes three CLASS grids. Extend it to a wider parameter
   region and compare the score and force at fixed error.
   Only matched posterior runs with diagnostics can support a scientific
   throughput claim.

No DISCO code, external emulator or replacement lowE likelihood is
used inside the ABCMB inference path.
