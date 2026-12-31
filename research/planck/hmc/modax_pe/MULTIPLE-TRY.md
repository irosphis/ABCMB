# Independent multiple-try updates for the Planck foregrounds

[Selection](multiple_try.py) · [Shared proposal and exact score](../foreground.py) ·
[Composition](conditional_step.py) · [Replay](conditional_replay.py) ·
[Finite-state balance test](test_multiple_try.py) · [Physical CPU check](multiple-try-host.json)

In the [32-chain moving run](ROUND-PIPELINE.md) the thermal SZ
amplitude limited joint bulk and tail ESS. Each conditional transition
already solves a triangular system for 512 Gaussian draws on the GPU.
There were 160,778 admissible attempts in 12,288 sets. The original
kernel selected the first admissible attempt. On average 13.08
candidates were available, including 58 empty sets. This motivates a
selection rule that keeps the same number of Gaussian solves and calls
the complete likelihood on one selected candidate.

## Detailed balance

Condition on the retained six cosmological parameters, three calibration
parameters and their physical sky. They determine the Gaussian proposal
and remain fixed throughout this step. Write $x$ for the current 18
foreground amplitudes and $q$ for the independent proposal density in
physical coordinates, restricted to the prior support. It includes the
Jacobian of the transformation
$u_\xi=\xi\sqrt{A_{\rm CIB}A_{\rm SZ}}$. Given the number of valid draws
and their slot indices, those draws are independent samples of $q$.
The count and slot law do not depend on $x$. An empty set gives a
self-transition.

For a valid set choose $y$ with probability proportional to

$$
 w(y) = (A_{\rm CIB}(y) A_{\rm SZ}(y))^{-1/2}.
$$

Let $M$ be the sum of the weights excluding the chosen slot. Reuse all
other slots in the reverse construction. For each fixed slot, the
forward proposal factor is $q(y)w(y)/(M+w(y))$ and the reverse factor
is $q(x)w(x)/(M+w(x))$. All other factors cancel. For the original
conditional posterior $\pi$ the log ratio is

$$
 \log r = \log\pi(y)-\log\pi(x) + \log q(x)-\log q(y)
   +\log[1+M/w(y)] - \log[1+M/w(x)] .
$$

The Metropolis rule $\min(1,r)$ makes the two fluxes identical for
each slot, auxiliary pool and count. Summing and integrating preserves
that balance. For one valid draw $M=0$, recovering first-valid MH.
The following foreground kernel preserves the conditional distribution
even on physical HMC rejection. The combined transition preserves the
joint target by composition.

For the pinned quadratic Plik templates $\pi/q$ is proportional to
$w$. Therefore the independently simplified log ratio is
$\log(M+w(y))-\log(M+w(x))$. Production computes the **full** expression
from the original score, prior and proposal terms. Replay checks this
identity and recomputes both the selection uniform and independent
acceptance uniform. It verifies that the selected slot covers the
draw in the weighted interval and that the competing mass is positive
exactly when at least two attempts are valid. Gaussian attempts use the
same chain and round keys as the original implementation. Selection
uses a separate fold-in domain.

Only the competing mass and the mass below the selected slot are added
to the per-chain trace. With the original simulation seeds and pinned Plik design the
[foreground replay](FOREGROUND-MEANS.md) recovers every nonempty
pool and compares its supported slots. Empty pools retain the original
state in both mean estimators. The raw proposal count, all Metropolis
scores, coordinate transforms and subsequent retained states remain
auditable. Candidate generation never reads other chains. The initial
pilot, HMC motion, lensing algorithm, true lowE table and number of
physical solves are unchanged.

## Checks

The finite-law test enumerates all three-slot draws on four states,
one forbidden. It uses a target with a ratio $\pi/q$ deliberately
different from the chosen weights and checks every entry of the
detailed balance equation. The JIT trajectory test also covers saved
rejections, a restarted chain and the reverse HMC diagnostic.

A CPU replay used 32 distinct physical spectra and the actual nuisance
parameters from the first states of the moving FP64 run. Each sky
remained fixed over 64 updates. The two runs used the same Gaussian
draws and same acceptance keys.

| Method | Moves / 2,048 | Empty pools | Largest log-ratio identity error | Largest rescore error |
| --- | ---: | ---: | ---: | ---: |
| First valid | 1,808 | 18 | 1.63e−11 | 4.10e−12 |
| Multiple try | 2,004 | 18 | 2.02e−11 | 1.37e−12 |

The CPU test alternates the retained-sky branches and poisons the
unused input with NaNs. It measures conditional moves. Posterior efficiency
requires full physical trajectories. Use the physical environment and run both commands on CPU.

~~~bash
python -m modax_pe.check_conditional "$DATA" out/stream first.json
python -m modax_pe.check_conditional "$DATA" out/stream pool.json --multiple-try
~~~

For a paired GPU run, use the [32-chain moving setup](ROUND-PIPELINE.md),
replace the post-run schedule comparison with `--pipeline-rounds apply`
and add `--multiple-try`. Keep the same positions, seed, whitening,
derivative bank and step count. Compare both cosmological and joint
ESS, especially the SZ amplitude and its tail. Never concatenate
chains across methods that reuse the random stream.

## Independent choice of the force and the foreground update

The [stream binder](conditional_step.py) takes a retained lensed sky
and the sampler's current position. Both the full Verlet driver and the
split driver use the same candidate law. A positive `--foreground` count
is required. Add `--multiple-try` to any physical preset to select the
weighted pool. Omitting it retains the first-valid rule. Candidate
selection has no dependence on the history of cosmological gradients.
For example, to use one freshly calculated force with the pool,

```bash
python -m modax_pe.physical_run core "$WORK" --positions "$POSITIONS" \
    --data "$DATA" --blocks 64 --passive-tau apply --multiple-try
```

The cache depends on the integrator.

* Split HMC computes a new force on the following orbit. Keep the
  accepted lensed sky, or the previous sky if the physical step failed.
* Verlet needs the force at the retained point for its next half-step.
  Choose the six derivative columns with the **physical** decision.
  Recontract them with the foregrounds selected by the **conditional**
  decision. This needs no new ODE integration.
* Frozen response HMC re-evaluates its deterministic response in the
  retained coordinates. The same endpoint correction still applies.

The [trajectory test](test_conditional_step.py) exercises both
foreground rules with four integrators on an analytic target. It checks
rejection, a discontinuous likelihood, checkpoint recovery and the
recomputed Verlet score. The measurements below use frozen response
HMC. They cannot predict a wall-time gain on a live-force trajectory.

## Full moving-grid experiment on one Tesla T4

[Numeric results](multiple-try-t4.json) ·
[Evaluated revision](https://github.com/irosphis/ABCMB/tree/eb5b9994b73588b991bfb12292cd31ddf2d24fec) ·
[Planck contours](https://drive.google.com/file/d/1Mq1AK5Lqc8EPCpMIf5zbgfsujL8husR2/view) ·
[Overlay with CLASS](https://drive.google.com/file/d/14gXlHcF5SuQ3xHwbDPR1fZTwoSrBMNEm/view)

Both runs used the moving FP64 endpoint, 32 chains, 384 iterations,
a fixed derivative bank, the same initial positions, metric, integration
angle and key stream, and 512 draws per foreground proposal. The first
96 iterations per chain are excluded from ESS and posterior moments.
The complete transition has one fresh physical endpoint, an orbit
decision and a separate conditional foreground decision, even after
an orbit rejection. No reconstruction likelihood was added.

| Quantity | First admissible | Multiple try |
| --- | ---: | ---: |
| Accepted orbits / 12,288 | 9,515 | 9,504 |
| Accepted foreground moves / 12,288 | 10,781 | 12,062 |
| Empty candidate sets | 58 | 57 |
| Foreground moves after rejected orbits | 2,390 | 2,717 |
| Thermal SZ amplitude bulk ESS | 3,115 | 7,823 |
| Thermal SZ amplitude tail ESS | 1,844 | 7,993 |
| Smallest bulk ESS across all 27 parameters | 3,115 | 3,299 |
| Smallest tail ESS across all 27 parameters | 1,844 | 2,905 |
| Largest rank split R-hat | 1.00779 | 1.00866 |
| Warm seconds per 32 orbits | 6.112 | 5.744 |
| Session seconds through the last sample | 2,839.8 | 2,722.9 |
| Minimum bulk ESS per second with pilot | 0.955 | 1.049 |
| Peak sampled board memory in MiB | 5,081 | 5,083 |

The SZ amplitude stopped limiting both ESS diagnostics. Cold matter
density now has both minima. The minimum tail ESS improved by 58%.
The change in mean squared displacement per dimension in the 27D
metric whitened with the CLASS covariance was +0.1553 ± 0.0109 per transition. In the cosmological
subspace it was +0.0009 ± 0.0118. These are paired standard errors
over 32 chains. The kernel acts directly on the foregrounds. The
cosmology result provides no evidence of an improvement there.
Wall times came from separate T4 allocations. No speed claim for
the selector itself follows from these times.

The new run yielded the following means and marginal posterior SDs.
Monte Carlo errors in the last column refer to the estimated mean.

| Coordinate | Mean | SD | MCSE |
| --- | ---: | ---: | ---: |
| Baryon density | 0.0223536 | 0.0001547 | 0.0000027 |
| Cold matter density | 0.120044 | 0.001391 | 0.000024 |
| H0 (km/s/Mpc) | 67.335 | 0.621 | 0.011 |
| Optical depth | 0.05461 | 0.00768 | 0.00010 |
| Log primordial amplitude | 3.04439 | 0.01585 | 0.00020 |
| Scalar tilt | 0.96412 | 0.00446 | 0.00007 |

The last eight steps were replayed in reverse for all chains. Maximum
log-ratio mismatch was 0.00001081, with zero SimAll mismatches.
At the recorded proposals, dropping lowE from the decision would
have changed 3,042 accept/reject outcomes. An independent CPU process
using Cobaya/clipy rescored 3,152 saved inputs with a maximum component
discrepancy of 7.28e-12. See the [CLASS checks](../reference/PHYSICAL-PAIRS.md)
for differences introduced by the Boltzmann and thermal calculations.

Owner archives with raw arrays, measured costs and command

[Part 1 of 5](https://drive.google.com/file/d/1PfG3B6smMWKdFGFnqZ0bMZppJUOJGh5i/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1IcFLhr64qkzQbVIaKujB-M5WTcKOB1bj/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1ToPZM4I-rVdRG_4iBITIMbHrgaIVZuRf/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1X4YOKjXTyueeQiH4htUef2fHL6IG-zqr/view) ·
[Part 5 of 5](https://drive.google.com/file/d/15fXxWAhcxMItl1gIKXirWcTz74MEXKRz/view)

## Live four-direction force, 16 chains

The second comparison uses fresh physical derivatives inside each
proposal, an FP64 moving-grid endpoint, the same 512 candidate draws
and a conditional update at the retained sky after either HMC
decision. The active block has nine coordinates. Each session ran
16 chains for 512 rounds, dropping 128 and retaining 6,144 positions.
Both use full TTTEEE, Commander TT and the original SimAll EE table.
Reconstruction is off.

| T4 measurement | [First admissible](https://github.com/irosphis/ABCMB/tree/de48b7e1bdc3355c632142bd99aba0ebf409d360) | [Multiple try](https://github.com/irosphis/ABCMB/tree/b5b0b5aa93cbeed4339ceecea9a9adffe38c32a9) |
| --- | ---: | ---: |
| HMC acceptance | 0.85413 | 0.85181 |
| Foreground acceptance | 0.87354 | 0.98071 |
| Maximum rank split R-hat | 1.00462 | 1.00408 |
| Minimum bulk ESS, all 27 coordinates | 2,480 | 3,351 |
| Minimum tail ESS | 1,505 | 1,900 |
| Seconds per warm round of 16 | 9.360 | 9.075 |
| Seconds to last forward sample | 5,893.8 | 5,798.4 |
| Minimum bulk ESS per elapsed second | 0.421 | 0.578 |
| Minimum tail ESS per elapsed second | 0.255 | 0.328 |
| Peak sampled board MiB | 9,459 | 9,433 |

Initial physical positions, pilot inputs, supplied covariance and
trajectory noise agree. Each session fitted the final curvature
independently, and the newer build also limits compile memory.
The fitted coordinate roots differ by 1.62e-7 in relative Frobenius
norm. The operator norm of the relative coordinate change is 5.04e-7
and the largest origin difference is 1.89e-6 or smaller. Separate
allocations, finite chains and these changes limit causal attribution
of the 37.3% bulk and 28.3% tail gains. The largest mean displacement
was 0.01451 control SD among the six cosmological coordinates and
0.03643 SD across all 27. The Hubble means differed by 0.00663
km/s/Mpc, with a paired chain standard error of 0.00411.

Across the 128 reversed paths the largest position and log-ratio
discrepancies were 1.45e-15 and 1.43e-5 respectively, with no SimAll
score mismatches. Removing SimAll from the saved endpoint decisions
would change 1,838 outcomes. A separate CPU process running Cobaya
and clipy checked 3,136 input rows. Component differences were below
6.60e-12. This checks the interface against the same likelihood
implementation. See the [CLASS comparisons](../reference/PHYSICAL-PAIRS.md)
for the separate issue of physical agreement.

Owner copies of the [corner plot](https://drive.google.com/file/d/1M_ErccLP8F3WIn40Q0tl--7nfhJaMyK3/view)
and [CLASS overlay](https://drive.google.com/file/d/1bvxV1EgQyQzPuUiIP2yAA6Ndtr4bKKA_/view)
use the retained draws. The raw arrays and commands are in four archives.

[Part 1 of 4](https://drive.google.com/file/d/1S1dWdboY7OpSzgH-UU5kup9ZJQPDHYnS/view) ·
[Part 2 of 4](https://drive.google.com/file/d/1ALXVwA6xppyo39oki6o-BKUS4rqMyMP2/view) ·
[Part 3 of 4](https://drive.google.com/file/d/1x3JqJ7EnQelWo4Mrc827khefI9X9_gee/view) ·
[Part 4 of 4](https://drive.google.com/file/d/1ubC1VFPmQz2cZ38cc7JPWvDsAyqFdosc/view)
