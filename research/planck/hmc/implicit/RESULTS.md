# Direct differentiation of ABCMB perturbations

2026-12-13 · [Methods and reproduction commands](../IMPLICIT.md) · [Full implicit differentiation](full.json) · [Grouped differentiation](grouped.json) · [Device timings](timing.json)

**Grouped implicit differentiation was fastest in this L4 experiment.** On the same L4 and at the same parameter points, a two-chain evaluation with gradients fell from 89.32 to 80.28 seconds, saving 10.1%. This comparison covers the direct Boltzmann solve, projection, lensed CMB spectra, the Planck log target, and the smooth force. Each HMC trajectory reused the starting force and required two new evaluations per round.

![Measured GPU evaluation times and CPU perturbation times](timing.png)

## Three algorithms on GPU

NVIDIA L4, 23,034 MiB, driver 580.82.07, JAX 0.8.1, BlackJAX 1.3, double precision. We retained flat ΛCDM with six cosmological and 21 nuisance parameters. All paths used 601 wavenumbers, a maximum multipole of 2508, and groups of 101 wavenumbers with the final five padding entries discarded. We used full Planck 2018 Plik TTTEEE, Commander TT, and the original SimAll EE without lensing reconstruction. Step control, cutoffs, and priors were unchanged.

The initial two-chain HMC run supplied both starting positions and all integration substep positions over two rounds, giving 10 physical parameter points. We checked the input coordinates element by element across all three algorithms. We timed the two initial positions separately. The remaining 8 positions formed 4 batches of two chains each. The table gives synchronized mean times in seconds. We detected no backend recompilation in any of the four warm batches.

| Differentiation | Background | Perturbations | Spectra and lensing | Likelihood and contraction | Total | Change in total |
|---|---:|---:|---:|---:|---:|---:|
| Through iterations | 4.34 | 81.05 | 3.92 | 0.0093 | 89.32 | Reference |
| Direct implicit | 4.31 | 73.20 | 3.93 | 0.0099 | 81.45 | -8.8% |
| Grouped implicit | 4.28 | 72.06 | 3.92 | 0.0092 | 80.28 | -10.1% |

The [GPU stage records](events.json) give the following perturbation times in seconds for the four batches.

- Differentiation through iterations took 81.08, 81.40, 81.13, and 80.57.
- Direct implicit differentiation took 72.92, 73.63, 73.36, and 72.91.
- Grouped implicit differentiation took 72.05, 72.45, 72.09, and 71.65.

All three paths ran sequentially on one Colab VM. The first process ran direct implicit differentiation and replayed the original algorithm. The second reused the environment and compilation cache. First calls to the perturbation stage took 358.8 seconds for direct implicit differentiation, including 250.4 seconds of XLA compilation events, 570.9 seconds for the original algorithm, including 457.8 seconds of compilation, and 319.8 seconds for grouped implicit differentiation, including 212.5 seconds of compilation. Shared initialization prevents interpreting these first calls as three independent starts from empty caches.

Whole-device memory sampled once per second peaked at 8,804 and 8,608 MiB for the two processes respectively. JAX reported peak active usage of 3,058.1 and 3,058.1 MiB. Whole-device readings include allocator reservations. We cannot separate the two paths in the first process. The Colab balance changed by 2.32 compute units during this experiment.

## Gradients and likelihoods

The table reports maximum differences from differentiation through the original iterations. We divide absolute forward differences by the absolute peak of each spectrum to avoid division by zero at TE crossings. Each spectrum derivative column uses a relative L² norm. We scale the six cosmological derivatives of the smooth log target by their proposal scales before comparing relative L² norms. The final two columns give absolute log likelihood differences.

| Method | Forward spectra | Spectrum derivatives | Six-dimensional smooth gradient | Total Planck | lowE |
|---|---:|---:|---:|---:|---:|
| Direct implicit | 6.38e-10 | 9.87e-07 | 2.58e-07 | 4.66e-07 | 0 |
| Grouped implicit | 1.05e-07 | 1.09e-05 | 3.88e-05 | 7.81e-05 | 0 |

We also reused the six pairs of positive and negative perturbations recomputed in the previous experiment at the first starting point, with one step size per parameter. Relative L² differences between smooth gradients and central differences were 0.01668%, 0.01669%, and 0.01679% in the order above. This checks one point within a single theoretical framework. The earlier discrepancy in low-multipole TT derivatives with respect to baryon density persists. Agreement between these algorithms leaves independent CAMB or CLASS validation open. See the [finite-difference summary](fd.json).

## HMC trajectories

We used velocity Verlet with two fixed steps of size 0.65. The full log target includes the original discrete lowE. The force comes from the remaining smooth terms and coordinate transforms. Each position update solves the equations again. CPU replay reconstructed momenta and decisions from recorded spectra, tangents, and random draws. All six decisions matched. We did not independently recompute every spectrum along the GPU trajectory. The original iteration path reevaluated gradients and log targets at the same positions without running a separate HMC chain in this comparison.

| Method | Seconds per two-chain round | Accepted | Max absolute acceptance probability difference in replay |
|---|---:|---:|---:|
| Direct implicit, two rounds | 164.52 | 3/4 | 9.72e-13 |
| Grouped implicit, one round | 162.72 | 1/2 | 2.22e-12 |

Each round includes the actual transition, synchronization, and stage timing overhead. We exclude end-of-round disk writes. The first round may include minor sampler compilation. These short trajectories demonstrate execution only. They cannot estimate cosmological ESS/s or posterior constraints. See the [replay records](replay.json).

## Small-grid CPU comparison

AMD EPYC 9V74, four-core container quota, two cosmologies, 38 wavenumbers, maximum multipole 64. Timings cover only perturbation evolution, including four cosmological directions that affect it. Each row alternates the two methods in one process and averages two warm evaluations per method. The rows ran separately under different loads. The grouped CPU implementation uses tridiagonal solves and a core LU factorization. The grouped GPU implementation reconstructs small blocks from the three diagonals for batched inversion. Both recover the required matrix entries at additional times using 28 directions.

| Method | Original in same process (s) | New (s) | Change | Max relative L² difference in spectra | Max relative L² difference in spectrum derivatives |
|---|---:|---:|---:|---:|---:|
| Direct implicit | 37.93 | 48.90 | +28.9% | 2.23e-08 | 1.5e-06 |
| Grouped tridiagonal solve | 38.21 | 33.90 | -11.3% | 2.23e-08 | 1.5e-06 |

An independent grouped prototype initially took 32.95 seconds versus 37.23 seconds for the original method in the same process. During integration into the solver option, one rerun converted the mode string to a Boolean and inadvertently used the first implementation. We excluded that run. The table uses results recorded after the fix with the active mode logged. See the [CPU statistics](cpu.json).

## Recommendations

Use `implicit_jvp=True` as the next L4 research baseline. Direct implicit differentiation accounted for 87% of the total savings and has a simpler implementation. Grouping was fastest but saved only another 1.17 seconds per batch and showed larger numerical differences from differentiation through the original iterations. The grouped run also changed process and compiled graph, so we cannot attribute those differences to column grouping alone. On small CPU grids, try `implicit_jvp="banded"` first. All switches remain optional and the original solver defaults are unchanged.

Even in the fastest version, perturbations still accounted for 89.8% of total evaluation time. Reducing the Jacobian direction count alone has limited impact. A useful next measurement would separate the 36 forward chord iterations, factorizations at four additional times, parameter source terms at seven stages, and six back substitutions per attempted step. Without those timings we cannot identify the dominant kernel.
