# Physical HMC with 16 parallel Planck chains

[Numeric results](two-step-t4.json) · [Corner plot](https://drive.google.com/file/d/1n78Cwn0DQVo9t43jjGd5htArmblrqGCX/view) ·
[CLASS overlay](https://drive.google.com/file/d/1PlknXRxoKeHxYfFfiVZTNqizHSjbIde_/view) · [Transition](SPLIT.md) · [Foreground update](CONDITIONAL.md)

## Result

On one Colab Tesla T4, 16 chains of 512 transitions produced
8,192 HMC proposals. Each proposal used two **fresh physical gradient**
calculations and one separate FP64 endpoint. Discarding the first 128
transitions per chain left 6,144 draws. The largest rank-normalized
split R-hat of the 27 parameters was 1.00514. Minimum bulk and tail ESS
were 1,808 and 2,563. The minimum bulk ESS per second including sampler
startup was 0.1952. At [this revision](https://github.com/irosphis/ABCMB/tree/1c5d2beb34f35959ddcec54ac7f11a16148cd37a),
the cosmological parameters had the following marginal constraints.
The last column gives the difference from the independent CLASS chain
means in units of the pooled Monte Carlo error.

| Parameter | Mean ± SD | 16th to 84th percentiles | MCSE of mean | Bulk ESS | Tail ESS | vs CLASS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 omega_b | 22.351 ± 0.155 | 22.197 to 22.507 | 0.0036 | 1838 | 3435 | +1.30 |
| omega_c | 0.120062 ± 0.001379 | 0.118692 to 0.121423 | 0.0000323 | 1824 | 2752 | −1.05 |
| H0 in km/s/Mpc | 67.320 ± 0.613 | 66.715 to 67.932 | 0.0144 | 1808 | 2860 | +1.02 |
| tau | 0.05444 ± 0.00792 | 0.04665 to 0.06219 | 0.000157 | 2557 | 3282 | +0.18 |
| ln(10^10 As) | 3.04415 ± 0.01612 | 3.02827 to 3.05979 | 0.000312 | 2667 | 3189 | −0.49 |
| n_s | 0.96403 ± 0.00436 | 0.95967 to 0.96841 | 0.000102 | 1834 | 3165 | −0.40 |

The physical model uses the shared [flat LCDM settings and priors](../reference/README.md).
The data are Planck 2018 Plik TTTEEE, Commander TT and the original
SimAll EE lookup. Lensed spectra, no reconstruction, linear matter
and a uniform prior in h. The likelihood has 21 nuisance parameters.
The [CLASS calculation](../reference/CLASS-HMC.md) has a different
theory code and independent random streams. Both use clipy. The
largest absolute change in a cosmological correlation was 0.0373 or
less. Across 30 comparisons of quantiles at 2.5, 16, 50, 84 and 97.5
percent, the largest difference was 1.93 pooled quantile MCSE or less.
Marginal agreement cannot exclude a smaller common numerical error.

[A matched 768-position comparison](../reference/PHYSICAL-PAIRS.md)
resolves changes of approximately 0.037 posterior SD in optical depth
and spectral tilt when reweighting to the original CLASS resolution.

## What runs where

* Two CPU workers prepare thermal and background inputs. A compiled
  queue overlaps these evaluations with the previous group's GPU work.
* Four groups of four chains calculate physical derivatives with
  ABCMB equations, modax and Enzyme. The proposal uses a mixed
  precision projection and FP32 perturbation integration. The
  [interior grid](GRID-KICKS.md) rounds only the force query. The
  two Gaussian-split steps each have length 0.58.
* The endpoint uses groups of eight, an [isolated FP64 compiler](DOUBLE.md),
  the [packed moving radial projection](ENDPOINTS.md) and the full
  likelihood. A finite difference of lowE contributes only to the
  proposal. The original tabulated value enters both endpoint energies.
* One conditional independence MH transition for the 18 foreground
  coordinates reuses the previous sky on rejection or the new sky
  on acceptance. The complete orbit, both MH tests and the foreground
  update run inside a JAX scan in blocks of eight rounds.

HMC accepted 7,354 of 8,192 proposals (89.77%). The foreground update
accepted 7,198, including 745 after an HMC rejection. In 33 cases all
512 candidates fell outside support. The existing foreground state
was retained. Holding proposals and uniforms fixed but omitting SimAll
would change 1,706 HMC decisions. CPU replay recovered both sets of
decisions, with maximum main log-ratio error below 1.04e-12. Rescoring
4,176 saved skies and positions with the Cobaya/clipy reference agreed
to 7.05e-12 per component.

The [foreground guard](CONDITIONAL.md) recorded 492 nonzero roundoff
residuals on re-decoding the fixed entries. The maximum scaled value
was 1.11e-16 to three significant digits. The physical proposal and
whitened position preserved all nine fixed entries exactly. The largest
absolute discrepancy in the entire reconstructed row was below
5.69e-14. Neither low-multipole score changed in any conditional step.

## Reverse launch and cost

A fresh reverse launch covered all 128 endpoints of the last block,
including eight rejected proposals. Neither kick had a changed force
or a changed probe cell. No SimAll scores changed. Maximum position
and momentum errors were 7.11e-15 and 1.78e-15. The largest absolute
sum of forward and backward log ratios was 7.16e-6 or less. Evaluating
a new FP64 spectrum at a numerically nearby position does not guarantee
a bit-identical likelihood.

| Measured task | Seconds |
| --- | ---: |
| Compile endpoint after lowering | 28.98 |
| Compile force after lowering | 101.38 |
| Compile full scan after lowering | 152.97 |
| Warm force for 16 chains | 6.062 |
| Warm endpoint for 16 chains | 4.554 |
| Through first eight rounds, including setup | 1208.09 |
| Warm median per round of 16 transitions | 15.957 |
| Through last sample | 9259.92 |
| Through separate reverse launch | 9386.86 |

These clocks overlap. Do not sum them. The warm force and endpoint
are measured independently. The scan carries the producer between
them. The board peaked at 9,471 MiB during the sampler. The timers
exclude provisioning, package installation and offline review. The
FP32 perturbation kernel images were already cached.

At the same 256 transitions per chain as the [CUDA endpoint control](GRID-KICKS.md),
the minimum bulk ESS was 909 versus 39 and minimum tail ESS was
1,390 versus 22. The largest R-hat fell from 1.324 to 1.017.
The schedules differ in foreground transitions, endpoint solver and
projection, interior grid, compiler allocation and random seed. These
are joint implementation results. They cannot isolate each change.
Both blocks of 256 are too short for the stated R-hat criterion.

## Reproduce

Use the [split environment](SPLIT.md). The archive includes the
position bank, code revision, environment, telemetry, analysis,
controls and raw traces. Extract all ZIP files into the same directory
and verify SHA256SUMS.

[Part 1](https://drive.google.com/file/d/18w3npN7LTPDXwXmXLJClnavsJqk21eS1/view) · [Part 2](https://drive.google.com/file/d/1SDsUlh-fwmFXIXZQmAtEcgd4HJkoCJlV/view) · [Part 3](https://drive.google.com/file/d/1rE_8VP0Gw2u4EVkJ6sa-JXRR_qs5ENzl/view) · [Part 4](https://drive.google.com/file/d/16VHMeYr_trpVGCeZP21EE6ixdvC0EePY/view) · [Part 5](https://drive.google.com/file/d/1aKlTsetP394OhO8wuw7Hrssms2orQDRu/view)

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" stream "$WORK/positions.npz" \
    --split --selected-saves --chains 16 --block 8 --blocks 64 --steps 2 \
    --dt .58 --seed 377819 --wave-tiles 1 --projection shared --width 2 \
    --groups 0 --host-workers 2 --lowe-secant --early-system --late-tau \
    --force-cells 4 --saha-panels --radial-families 2 --bounded-sky \
    --limber-blocks --angular-response --endpoint-sky packed --chain-groups 4 \
    --group-pullback --modax-endpoint --merge-saves --join-values --foreground 512 \
    --grid-kicks --prefetch --interleave --wave-precision float32 --reduce-waves

JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.stream_analysis \
    out analysis controls/modax controls/class
```
