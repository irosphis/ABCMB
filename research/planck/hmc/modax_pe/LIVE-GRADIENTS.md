# A faster physical HMC force on a Tesla T4

[Trajectory](TIMESCALE.md) · [Step control](FOLLOWERS.md) · [Limber sweep](../projection/limber_sweep.py) · [Build memory](BUILD-LIFETIME.md) · [Launch guide](RUN.md)

## A matched 16-chain comparison

Both jobs took 512 rounds of 16 independent transitions. Each trajectory
uses a freshly integrated ABCMB response at the slow midpoint. Four
cosmological seeds pass through the perturbation solver with modax and
Enzyme. Log amplitude and tilt enter through the primordial spectrum.
Four likelihood kicks share these six columns while the faster coordinates
move. There is one additional FP64 value solve for the proposed endpoint.
The retained state already stores its value.

The approximate force uses mixed precision, reduced angular work and a
one-bin secant for lowE. At acceptance we recompute the moving-grid
lensed spectra and include the full Plik TTTEEE, Commander TT and
original SimAll EE terms. The 21 nuisance parameters include three
calibrations. A separate conditional step can move foreground amplitudes
after either HMC outcome. The prior is uniform in h. There is no lensing
reconstruction likelihood.

The matched controls have the same starts, seed 513289, chain layout,
step size 1.16, number of kicks and foreground rule. The changes are
complementary.

* The primary perturbation history supplies the starting states of
  derivative copies. [Follower integration](FOLLOWERS.md) moves the
  adaptive ceiling to the relevant hierarchy phases. The optical
  derivative skips only [certified homogeneous segments](PASSIVE.md).
  Both runs use this skip during sampling. The control also measures
  it on pilot inputs.
* A GPU sweep integrates the Limber moments of the matter history for
  the force. The FP64 endpoint pairs the ordered radial projection
  with a combined angular calculation. The control uses packed radial
  evaluation.
* [Build retirement](BUILD-LIFETIME.md) keeps the two CPU thermal
  programs while releasing transient compiler state. RSS fell from
  7,598 to 4,124 MiB and then from 6,058 to 4,132 MiB. The second
  release precedes scan compilation.

## Timing and mixing

| Metric | [Control](https://github.com/irosphis/ABCMB/tree/de48b7e1bdc3355c632142bd99aba0ebf409d360) | [New run](https://github.com/irosphis/ABCMB/tree/b5b0b5aa93cbeed4339ceecea9a9adffe38c32a9) |
| --- | ---: | ---: |
| Isolated force / 16 rows, s | 4.952 | 4.357 |
| Isolated value / 16 rows, s | 4.422 | 3.521 |
| Lowering / compilation of scan, s | 10.17 / 172.36 | 30.60 / 150.09 |
| Elapsed through first eight rounds, s | 1,285.3 | 1,473.2 |
| Median warm round, s | 9.253 | 7.840 |
| Proposals per warm second | 1.729 | 2.041 |
| Sum of synchronized forward blocks, s | 4,739.9 | 4,015.1 |
| Elapsed through last forward block, s | 5,960.1 | 5,432.7 |
| Board peak, MiB | 9,461 | 9,433 |
| HMC acceptance | 0.91443 | 0.91382 |
| Maximum rank split R-hat | 1.00923 | 1.00919 |
| Minimum bulk / tail ESS | 1,736 / 2,166 | 1,731 / 2,138 |
| Minimum bulk ESS/s | 0.2913 | 0.3187 |
| Minimum tail ESS/s | 0.3634 | 0.3935 |
| Sustained diagnostic crossing, s | 5,069.7 | 4,679.3 |

Warm rounds took 15.3% less time. Startup made a difference. Through
round 136 the new worker still trailed the control by 5.6 s. At round
144 it was ahead by 5.7 s and stayed ahead at every later block.
The complete run saved 527.4 s. The two minimum effective rates
rose by 9.4% and 8.3%. Rates use all elapsed sampler time through the
last forward block, including the 128 discarded rounds per chain.
They exclude installation, reverse replay and CPU postprocessing. The
isolated programs have their own timings. The scan overlaps work and
has a different compiler schedule. These two separate T4 allocations
do not isolate the individual contribution of each change.

## Posterior and transition checks

Of 8,192 proposals, 7,486 were accepted. There were 23 different
HMC decisions and 33 different conditional decisions relative to
the matched control. Excluding lowE at fixed proposals would have
changed 1,655 HMC decisions in the new run.

The 6,144 retained states gave $H_0=67.297\pm0.614$ km/s/Mpc
(mean and posterior SD). Across the same 16 chain IDs the change
from the control was $-0.00099\pm0.00120$ km/s/Mpc (paired mean
and its standard error). The largest mean difference was 0.00161
control SD over the six cosmological parameters and 0.00578 SD over
all 27. Common random numbers are useful for this comparison. These
two populations cannot be pooled as independent samples.

Reversing 128 trajectories, including seven rejections, gave maximum
position residual $6.22\times10^{-15}$ and log-ratio residual
$1.60\times10^{-5}$. No SimAll entry changed on reversal.
A separate CPU Cobaya process rescored 6,256 saved rows. The
largest component difference was below $6.0\times10^{-12}$.
Both interfaces use clipy, so this is a same-spectrum adapter check.

## Reproduction

For the exact software and input manifests use the recorded commit
and raw archive. The following [current driver](physical_run.py)
command reproduced all 40 sampler options in a local prepare-only
check. The measured run used the pinned low-level suite.

~~~bash
python -m modax_pe.physical_run optimized "$WORK" --positions "$POSITIONS" \
  --data "$DATA" --endpoint-sky ordered-combined --blocks 64 --seed 513289 \
  --sweep-limber --adaptive-followers --passive-tau apply --bounded-build --install
~~~

### Owner data

[Cosmological corner plot](https://drive.google.com/file/d/1k-usZ0GxvprU51u17JYo683xgZxS-4Ih/view) ·
[Overlay with CLASS](https://drive.google.com/file/d/1TXV9UfLs1MWPOi7UsgH_EqFDQ2iHHLj6/view)

[Part 1 of 7](https://drive.google.com/file/d/1M8uJc55tB_9s8oguEl3PuPbLHi0X8Pc-/view) ·
[Part 2 of 7](https://drive.google.com/file/d/1MCprzP1Y-hNItlGoyLIzKEBK3ShFGb3V/view) ·
[Part 3 of 7](https://drive.google.com/file/d/1f9dbfccL4ZrZ6xoxIhtTe4_82oA_84XD/view) ·
[Part 4 of 7](https://drive.google.com/file/d/1_ZzNbYQmr5kSlCOKj3W-xCJATf4REENR/view) ·
[Part 5 of 7](https://drive.google.com/file/d/1td6FYmExy24hbjEXf5weGLCK7n7d3aZv/view) ·
[Part 6 of 7](https://drive.google.com/file/d/1C3wWAiJZjtmmVxOqhRrWf-QL1OROstCC/view) ·
[Part 7 of 7](https://drive.google.com/file/d/1o6WHoHXuHGSpM5OSDuVVCN8_jpg7F8BC/view)
