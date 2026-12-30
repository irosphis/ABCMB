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
to the per-chain trace. The saved trace alone cannot reconstruct every
discarded Gaussian vector. The raw proposal count, all Metropolis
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
