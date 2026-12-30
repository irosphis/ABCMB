# A single FP64 evolution over sixteen cosmologies

This reader removes a second launch and a second traversal of integration
phases. Both modes use the same compiled modax functions, phase reductions,
adaptive settings, input arrays, output channels and ordering in k. One
launch per phase covers 16 × 200 trajectories. The serial control calls
the same functions with half as many trajectories twice using a device
loop and returns the joint history. Both feed the same moving, lensed
FP64 sky and the three 2018 likelihood components. The optical map still
runs in pairs to bound temporary storage.

A one-slot queue computes a background on the CPU while the GPU processes
the previous batch. This schedule requires independent physical positions.
A live Markov chain can only prefetch a different chain whose position is
already known. Any switch to the wider kernel in a production scan must
account for lost overlap as well as integration time.

## Numerical control

Use the 48 rounds by 16 chains of [the retained-state replay](../reference/PHYSICAL-PAIRS.md).
Each of the 768 states has all 27 parameters and a recorded set of scores.
Only the parameters, old scores, round numbers and source hash go to
the GPU worker. The first six groups also run the serial control. A
separate cold call precedes those comparisons. Alternate the order to
reduce sensitivity to clock changes. Check every saved channel and
the complete adaptive counters before projection.

The two full-width solves at each position share the unpacked inputs,
the moving output grid, the recombination history and all projection
settings. The nominal solve uses a maximum step of 0.03 in log scale
factor. For the refinement use 0.0075, scale the error tolerances by
0.04 and raise the step budget from 2048 to 8192. No modes, source
channels, physical switches or multipoles are dropped. Higher resolution
of the perturbation integrator alone does not address possible errors
in the thermal history, k or angular sampling, or the lensing integral.

The offline analysis reconstructs the original positions by round and
chain. It checks hashes against the CLASS control and verifies the
telescope of reweighted means from the retained endpoint to the new
nominal, the refined endpoint and the tighter CLASS computation.
The raw SimAll contribution is kept in every difference.

## Reproduce

Use the modax and Planck environment of [the FP64 endpoint](ENDPOINTS.md).
In a fresh directory with the HMC module on the import path, set
`BASE` and `TIGHT` to the extracted paired and tighter CLASS archives,
`DATA` to the Planck root and `UPSTREAM` to the pinned ABCMB sources.
Use the same 250 ms GPU monitor as for the inference run.

```bash
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.endpoint_batch \
  collect "$BASE/paired" positions.npz
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" endpoints positions.npz
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.endpoint_resolution \
  out "$BASE/paired" "$TIGHT/tight" comparison.json --bands-data "$DATA"
```

## Selecting the same layout in the HMC scan

For a [reused pilot](PILOT-BANK.md) pass `--wide-endpoint` to
`physical_run.py response`. The driver joins two groups of eight and
removes `--prefetch`, since no second group remains. The ordinary
response recipe joins four groups of four into two groups of eight
and overlaps the two. In both cases, the moving sky uses pairs.
Changing the grouping changes the restart signature. The wider mode
requires a fresh run. It does not alter the number of chains, the pilot
response, the transition law or the number of physical solves.

## Tesla T4 measurement

[End-to-end numeric report](endpoints-t4.json) · [GPU revision](https://github.com/irosphis/ABCMB/tree/4a2300e4b1a75e62f818462dd98827e589d960a2) ·
[Part 1 of 2](https://drive.google.com/file/d/1fpbiGTWuHuVvTsuWha4PqXEmPI4fH0EJ/view) ·
[Part 2 of 2](https://drive.google.com/file/d/1086iWAgQxxk76BvecoDjr90PWRebxING/view)

The six alternating comparisons of 16 physical positions each gave
mean evolution times of **1.35948 s for two groups of eight** and
**0.92715 s for one group of sixteen**. The larger launch saved
31.8% of the elapsed ODE time. Paired speed ratios were 1.458–1.476.
All adaptive counters and all saved histories matched exactly between
the two launch widths.

The production decision also depends on when CPU work can start. The
median 16-row host preparation took 0.789 s over the last 42 groups.
A new Markov state must be available to prepare its thermal inputs.
The old response sampler exposed 0.294 s of host time per 16-chain
transition with the second half prefetched. The 0.432 s saving
for the ODE alone cannot establish a corresponding gain per transition.

| One wide call for 16 rows | Nominal | Refined |
| --- | ---: | ---: |
| Mean ODE time over last 42 calls, s | 0.94151 | 3.21856 |
| Mean lensed projection and score, s | 2.72128 | 2.71995 |
| Trial steps over all 768 positions | 79,862,595 | 268,582,613 |
| Rejected steps | 2,799,446 | 5,450,173 |

The first nominal projection took 30.90 s. Its first evolution had
already run during the width comparison. The first refined evolution
including compilation took 260.44 s. End-to-end worker time was
1,101.63 s, including both accuracies and the paired width experiment.
The sampled peak on the board was 5,061 MiB. The separate CPU
Cobaya/clipy process checked all 1,536 sets of spectra and parameters.
The largest score component discrepancy was 5.92e-12 or less.

### Which change moves the inferred parameters?

The [retained positions](../reference/PHYSICAL-PAIRS.md) have their
original chain weights. Each line below reweights those same rows to
both listed models. The last column gives the shift toward the second
model in units of the original posterior standard deviation. The
uncertainty is the paired Monte Carlo standard error.

| Change | Centered RMS of log likelihood | Max absolute difference | SimAll changes | Shift in h |
| --- | ---: | ---: | ---: | ---: |
| Retained to nominal wide | 0.000000602 | 0.00000905 | 0 | −0.00000002 ± 0.00000002 |
| Nominal to refined | 0.008754 | 0.03163 | 0 | +0.000773 ± 0.000328 |
| Refined to tight CLASS | 0.16033 | 0.68712 | 675 | −0.06658 ± 0.00578 |
| Retained to tight CLASS | 0.16376 | 0.68292 | 675 | −0.06581 ± 0.00591 |

Tightening the ABCMB perturbation integrator moved the six means by
at most 0.00209 posterior standard deviations (baryon density). This
change costs 3.42 times as much for the ODE and leaves a clearly
resolved discrepancy against tight CLASS. The main residual is outside
the improvement obtained by this step and tolerance refinement. The
experiment holds the remaining ABCMB settings fixed and cannot
separate their numerical errors from physical model differences.
