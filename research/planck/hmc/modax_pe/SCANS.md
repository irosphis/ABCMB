# Full Planck trajectories with physical derivatives on a Tesla T4

[Integrator and derivative formulas](DIRECT.md) · [Numerical results](scan-times.json) ·
[Independent replay](replay_direct.py) · [Earlier isolated measurements](WIDTHS.md)

**Two chains took 15.57 s per warm round with modax and 19.59 s with
cooperative CUDA.** Both completed 16 rounds and accepted 24 of their
32 proposals. The whole modax benchmark took 8.21 minutes longer
because startup and the extra derivative tests outweighed these savings.
This experiment checks the gradient sampler. It cannot measure posterior
uncertainties or effective sample rates from 16 transitions per chain.

## Work in each round

The unchanged [solver tree](https://github.com/irosphis/ABCMB/tree/3a3aee8322bb17839dfd930f475dd37b82667111/research/planck/hmc/modax_pe)
ran in separate processes on the same Colab T4 with 15,360 MiB and
driver 580.82.07. The [locked environment](cu13.txt) includes
JAX 0.8.1, BlackJAX 1.3, modax 0.9.0 and numba-enzyme-cuda 0.5.0.
Both processes used the same two starts, whitening matrix, velocity
draws and decision keys. The CUDA run constructed the matrix once.
The second process loaded it. The random seed was 270319.

Each round advances both chains. Each chain uses three velocity Verlet
steps of size 0.2 with the previous retained force available at entry.
This takes **three batched joint evaluations** and six fresh direct
Boltzmann solutions per round. Across 16 rounds each backend evaluates
96 new cosmologies in 48 batches. The [proposal with a fixed quadratic
expansion](../TANGENT.md) has a different cost model and does not enter
these measurements.

The two nested JAX scans include the BlackJAX integrator, exact score
correction and rejection handling. Background and HyRex computations
remain on CPU. A callback packs 132 leaves into two arrays, returning
16,207,024 bytes per pair per drift. This is 48,621,072 bytes per
round excluding the small inputs and protocol overhead. The GPU
integrates the perturbations for 200 physical wavenumbers per cosmology
and propagates four physical sensitivities. The common FP64 projector
returns lensed spectra and six physical columns. The other 21
coordinates are Planck nuisance parameters. Both targets contain
Plik TTTEEE, Commander TT, the original SimAll EE table and the same
prior, with no lensing reconstruction. The entire path uses FP64
for physical floating-point calculations.

CUDA uses the cooperative solver with event alignment and register
factors. The modax reader uses the compact background, one derivative
per thread, late-state compression and the [0.03 step ceiling](step_limit.py).
The input cosmologies are identical. The adaptive integrators and
the coefficient representations differ.

## Synchronized timings

| Measurement | CUDA | modax |
|---|---:|---:|
| Model setup, s | 119.07 | 117.58 |
| First staged joint call, s | 230.63 | 682.31 |
| Staged joint median, s | 6.586 | 5.299 |
| Compiled independent-row force median, s | 6.555 | 5.007 |
| Compiled direct transpose median, s | 6.288 | 5.062 |
| Scan lowering, s | 4.09 | 5.22 |
| Scan compilation, s | 69.77 | 117.68 |
| Four-round blocks, s | 75.77, 77.62, 78.36, 78.66 | 62.91, 62.54, 61.81, 62.29 |
| Warm round, s | 19.590 | 15.573 |
| Warm chain proposals/s | 0.1021 | 0.1284 |
| Wall time through the first block, s | 823.74 | 1364.10 |
| All 16 rounds including writes between blocks, s | 311.18 | 250.28 |
| Benchmark session, s | 1059.16 | 1551.47 |
| Board memory sampled during the scan, MiB | 8657 | 10283 |
| JAX allocator peak so far, MiB | 4212 | 4212 |

Force medians use two synchronized warm calls. A warm round is the
median duration of the last three blocks divided by four. The scan
reduces warm wall time by 20.5% and improves throughput by 25.8%.
The session runs from the benchmark timer start through the final
checkpoint. It includes both derivative implementations and their
compilation, the staged comparison and the trajectory. It excludes
VM allocation, package installation and later CPU audits. Time to
the first block differs by 540 s. At the measured warm rates this
would take roughly another 135 rounds to recover under this particular
protocol. The first staged call includes compilation and execution.
Scan lowering and compilation measure a later step with kernels already
built. The earlier [width comparison](WIDTHS.md) ran the forward path
and several other tests first. Those startup costs are not interchangeable.

The device trace was sampled at approximately 250 ms. The longest
interval between records during these two processes was 373 ms.
This can miss short peaks. JAX reports only its own allocations. The
sampled board peak for modax was 1626 MiB higher.

## What the independent-row rule contributes

The independent-row force agrees with the direct transpose of the
same six-column physical JVP to maximum absolute differences of
3.56e-15 on CUDA and 5.78e-15 on modax. Within each backend the two
rules returned the same component values and spectra. The ratios
of the two force medians were 1.042 and 0.989 respectively. There
is no large speedup from the rule in these tests. Both paths already
use physical columns, so the expensive basis of unit seeds that the
DISCO-EB example removes was absent. The observed savings instead
come primarily from the [parallel layout and late equations](WIDTHS.md).
The backend with Enzyme cut the last staged perturbation solve from
3.632 to 2.414 s. The projector still cost 1.928 and 1.971 s.

At the two initial positions, modax minus CUDA log likelihoods were
+0.001868 and +0.002183. The corresponding relative differences of the
scaled six-parameter smooth force were 0.0693% and 0.2344%. Maximum
absolute differences in lensed TT, EE, BB and TE were 0.00608,
3.48e-5, 7.67e-8 and 0.000781 square microkelvin or less in D-ell.
Inside each backend the force after compiling the entire objective
agreed with the staged transform within 3.60e-12 in relative norm.
The chain positions begin to diverge after the first kick.

## Decisions and lowE

| Paired short-run diagnostic | CUDA | modax |
|---|---:|---:|
| Acceptances by chain | 11, 13 | 11, 13 |
| Mean acceptance probability | 0.83027 | 0.83022 |
| RMS log ratio with SimAll removed | 0.03836 | 0.03849 |
| RMS change in raw SimAll | 0.59390 | 0.59389 |
| Largest absolute full log ratio | 2.28288 | 2.28279 |
| Decisions changed by omitting SimAll | 7 | 7 |

The CPU replay reconstructed all drifts, both half kicks, transforms,
decisions and retained states. It checked the final force and key
against the checkpoint. The largest absolute replay residual over
the numerical checks was below 3.60e-13. The two runs agreed on every
decision with the same uniforms. Their maximum difference in acceptance
probability was 0.00117. This coupling alone cannot establish agreement
of posterior means. In each run seven of the eight rejections would
become acceptances if the original SimAll correction were omitted
for those same proposals. The force omitted SimAll. The true endpoint
score always included it.

A [separate Cobaya process](../reference/verify_saved.py) rescored
200 input skies, counting all internal and final proposals plus the
two staged and two compiled initial evaluations for each backend.
Maximum absolute differences for Plik, Commander, SimAll and the
prior were bounded by 3.87e-12, 5.69e-14, 5.69e-14 and 7.33e-15.
Both likelihood paths use clipy. This comparison holds the sky fixed.
The [analytic jump control](DIRECT.md) checks the correction on a
known distribution without the cosmology solver.

## Reproduce

Follow [the direct workflow](DIRECT.md) at the measured solver revision
with the final settings `direct 1 drop`. Use the current analysis revision
for the expanded checkpoint replay and comparison. After saving
`scancuda.json` and `scanmodax.json` in the current directory, run

```bash
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.compare_scans out . trajectory.json
```

The [larger batch test](WIDE.md) on the same session measures physical
scores in separate processes. It has no chain proposals and its wall
time is excluded from this report.
