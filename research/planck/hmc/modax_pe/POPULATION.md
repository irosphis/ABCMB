# Separate the number of Markov chains from the number of response points

[Physical driver](RUN.md) · [Solver grouping](WIDE-ENDPOINTS.md) · [Derivative bank](PILOT-BANK.md) · [CPU check](population-host.json)

A launch with 16 cosmologies saves a second traversal of the integration
phases. With 16 chains this removes the opportunity to overlap the CPU
background with the previous group's GPU calculation. The new population
mode keeps two independent batches of 16. A single host producer prepares
group two during group one's evolution and projection. A JAX scan retains
one state, momentum draw and Metropolis test per chain. The queue is empty
between rounds. The first background of each round still incurs a wait.

Let $B$ be the number of live chains, $W$ the number of endpoints per
physical launch and $P$ the number of pilot Jacobians. The production worker
holds $P=16$ fixed. It uses one of the following layouts.

| $B$ | $W$ | Physical launches per round | Queued host batches per round |
| ---: | ---: | ---: | ---: |
| 16 | 8 | 2 | 1 |
| 16 | 16 | 1 | 0 |
| 32 | 8 | 4 | 3 |
| 32 | 16 | 2 | 1 |

The launch width changes neither the adaptive work per successful step
nor the moving line-of-sight quadrature. Each proposed cosmology receives
a fresh FP64 sky and the full Plik TTTEEE, Commander and SimAll target.
The reconstruction likelihood stays off. The six physical derivatives for
the momentum kick use a fixed average or an [affine basis](LINEAR-RESPONSE.md)
formed from the same 16 pilot positions. Only the smooth score pullback
and foreground algebra are performed across all $B$ rows at once.

## Initialization and replay

* Read all 384 distinct starts from the pinned CLASS fixture. Use the first
  $B$ for initial states. Estimate the mean and covariance on the remaining
  $384-B$. This deliberately changes the metric for the wider population.
* Recover the original 16-start recipe separately. Verify both recipes, the
  complete current starting rows, the derivative file hash and the original
  likelihood and prior settings. Rescore all 16 pilot rows.
* Form the curvature correction in the new coordinates at the 16 original
  anchors. The correction is fixed before the first trajectory. Save the
  full live metric and only the 16 physical derivative rows.
* The response audit uses the recorded number of derivatives, independent
  of the active population. It replays both the proposal and refreshed
  force with the actual sky. A changed population requires a fresh start.

[CPU replay](population_replay.py) at 32 saved FP64 endpoints used both
force laws. The maximum absolute per-component score difference from the
GPU archive was $5.23\times10^{-12}$. On CPU the maximum difference
between two 16-row calls and one 32-row call was $6.83\times10^{-13}$
for scores and $3.55\times10^{-14}$ for transformed forces. The input
coordinates round-tripped to $5.69\times10^{-14}$. This check does not
run the ODE or time the asynchronous host queue.

Use the summary and bank from the [original pilot](PILOT-RESPONSE.md)
and the first two nominal groups from the [FP64 endpoint archive](WIDE-ENDPOINTS.md).
The verification program pins the derivative bank to the version used in
this replay. To use another verified bank for sampling supply its own SHA.

~~~bash
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.population_replay \
  "$DATA" "$POSITIONS" pilot.npz "$PILOT_STREAM/summary.json" "$ENDPOINTS" check.json
python "$HMC/modax_pe/physical_run.py" response "$WORK" --seed 728391 \
  --positions "$POSITIONS" --data "$DATA" --chains 32 --wide-endpoint \
  --pilot-bank pilot.npz --bank-sha256 "$PIN" --prepare-only
~~~

Inspect the invocation before removing `--prepare-only`. Select the affine
force with `--linear-response`. Report elapsed time per proposal, effective
sample sizes per second and the derivative preparation charge separately.
The population and covariance both change, so a sampling comparison alone
cannot identify the benefit of overlap.
