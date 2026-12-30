# Changing the theory at the same 768 retained HMC positions

[Sampler and diagnostics](../modax_pe/PHYSICAL-HMC.md) · [Full paired result](physical-pairs.json) ·
[Band decomposition](physical-bands.json) · [Method](REWEIGHT.md)

Independent-chain comparisons and matched differences answer different
questions. The six marginal means of the split HMC run agree with the
old CLASS chain within 1.30 pooled Monte Carlo standard errors. Repeating
both calculations at the same sampled positions can resolve a smaller
difference, because the two estimates share the sampling fluctuations.

## Inputs and checks

The paired comparison used all 16 chains at 48 equally spaced
post-discard rounds from 129 to 505, with stride eight. All positions
are distinct. The spectrum is the one **retained** after the HMC
decision. Foreground amplitudes are the ones retained after the second
decision. Both theory paths use the same values for all 27 sampled
inputs. The independent CPU reference ran Cobaya with the original
CLASS configuration. Both likelihood implementations use clipy, in
separate NumPy and JAX processes.

Rescoring the saved ABCMB skies on the CPU agreed with all three stored
scores to within 5.23e-12. After the common normalization adjustment,
all log-prior differences were below 1.73e-13. Recomputing the lensed
sky using CLASS took 4,905 worker seconds including posterior evaluation
and spectrum retrieval. This is a numerical comparison against a
specified resolution of CLASS.

## Reweighting towards the original CLASS reference

Each shift is the estimated change of the mean in units of the sampled
ABCMB standard deviation. The error is the Monte Carlo standard error
of the **paired** change. It does not cover the uncertainty of a
numerical method.

| Parameter | Shift | Paired MCSE | TT contribution | TE contribution | EE contribution |
| --- | ---: | ---: | ---: | ---: | ---: |
| omega_b | −0.02459 | 0.01261 | +0.02483 | −0.05449 | +0.00416 |
| omega_c | +0.01943 | 0.01186 | +0.00148 | +0.03112 | −0.01095 |
| h | −0.01949 | 0.01231 | +0.00839 | −0.03911 | +0.00914 |
| tau | −0.03652 | 0.01138 | −0.01447 | −0.02139 | −0.00075 |
| ln(10^10 As) | −0.00577 | 0.01148 | +0.01345 | −0.01774 | −0.00100 |
| n_s | +0.03656 | 0.01153 | +0.04227 | −0.02216 | +0.01338 |

The three columns on the right refer only to Plik. The numeric record
also includes Commander and SimAll. The [likelihood path integral](spectral_shift.py)
uses the exact midpoint derivative of the quadratic Plik term in spectrum
space. Reassembling all bands and both low-multipole components
reproduced the total score difference to within 6.07e-12.

The total log-likelihood change ran from −0.8503 to +0.9890 and its
centered RMS was 0.31474. The component SDs for Plik, Commander and
SimAll were 0.31454, 0.00340 and 0.00375. SimAll changed in 525 rows.
Each parameter shift assigned to this term had magnitude below 0.00013
posterior SD. The weight-only Kish fraction was 0.9040 and the largest
normalized weight was 0.337% or less. These statistics exclude serial
correlation, which enters the paired errors through the influence ESS.

Absolute differences in lensed bandpower over multipoles 2–2508
reached 2.0345, 0.1486 and 0.0332 square microkelvin for TT, TE
and EE, respectively. The leading tilt contribution was +0.0645
posterior SD from TT at multipoles 1000–1499. Other bands cancel
much of it. A previous [resolution study](RESOLUTION.md) found this
band sensitive to CLASS resolution. Its contribution alone cannot
identify the responsible solver.

## Replay

Download both parts of the retained-position archive and unpack them
together.

[Part 1](https://drive.google.com/file/d/1EGsLACEU7EAYz0wCuk8l6ySmcLy9kd5x/view) · [Part 2](https://drive.google.com/file/d/1DvtRnQNmT-hxeGfbowtGkaw0Vg-NH4cQ/view)

Use the [isolated reference environment](README.md) for the first
command. It is needed only when starting from the raw sampler archive
instead of the paired spectra. Use CPU JAX with FP64 for the second.

```bash
export PYTHONPATH="$HMC:$HMC/reference:$HMC/..:$HMC/../../.."
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CLIPY_NOJAX=1 \
  python "$HMC/reference/paired_stream.py" out/stream "$DATA" paired
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m reference.resolution_stream \
  paired physical-bands.json --bands-data "$DATA"
```

## Resolution of CLASS on all 768 positions

[Measured changes and band decomposition](physical-resolution.json) ·
[Tight CLASS output](https://drive.google.com/file/d/1HmDWztZr755UmxERyKemmjTx0mpqUdm-/view) ·
[Precision controls](../forward/class_anchor.py)

A second CLASS run at the same sampled optical depths used the TIGHT
hierarchies, denser time, wavenumber and multipole grids, and smaller
perturbation tolerance. Lensing, the three Planck components, all
27 input values and the priors are unchanged. Three CPU workers took
11,293 s of wall time and 33,838 summed worker seconds. Mean CPU
reference time per input was 44.06 worker seconds.

| Comparison | Centered RMS of log likelihood change | Largest absolute change | SimAll changes / 768 |
| --- | ---: | ---: | ---: |
| ABCMB to original CLASS | 0.31474 | 0.98899 | 525 |
| Original to tight CLASS | 0.25305 | 1.02455 | 681 |
| ABCMB to tight CLASS | 0.16376 | 0.68292 | 675 |

Reweighting from the same ABCMB state bank gives the following shifts
in units of the original ABCMB sample SD. The errors refer to
paired Monte Carlo uncertainty. The middle column measures how much
the reference itself moved. The three columns share the same draws.

| Parameter | ABCMB to original CLASS | Original to tight CLASS | ABCMB to tight CLASS |
| --- | ---: | ---: | ---: |
| omega_b | −0.02459 ± 0.01261 | −0.00004 ± 0.00997 | −0.02463 ± 0.00566 |
| omega_c | +0.01943 ± 0.01186 | +0.03404 ± 0.00995 | +0.05347 ± 0.00571 |
| h | −0.01949 ± 0.01231 | −0.04632 ± 0.01029 | −0.06581 ± 0.00591 |
| tau | −0.03652 ± 0.01138 | +0.03139 ± 0.00887 | −0.00513 ± 0.00583 |
| ln(10^10 As) | −0.00577 ± 0.01148 | +0.02426 ± 0.00895 | +0.01848 ± 0.00629 |
| n_s | +0.03656 ± 0.01153 | −0.08712 ± 0.00954 | −0.05056 ± 0.00609 |

The largest residual at tight resolution is the shift in H0 of
−0.0398 km/s/Mpc. TE contributes −0.03887 posterior SD and TT
contributes −0.02817. TT at multipoles 600–999 accounts for −0.02972
on its own. The tilt shift changes sign when CLASS is refined. The
standard deviations of the three component differences are 0.16314
for Plik, 0.00143 for Commander and 0.00658 for SimAll. The joint
weight fraction is 0.974 by the Kish criterion. Log likelihood
reconstruction closes within 6.53e-12. Frequent SimAll changes
therefore coexist with a larger high-multipole contribution.

These numerical differences are resolved in a paired comparison
even when separate chains agree within their sampling errors.
The TIGHT setting still has numerical error. This experiment cannot
isolate a particular ABCMB approximation as the cause.

Unpack the tight result next to the original paired records, or
regenerate it with the first command in the CPU environment. The second
command uses CPU JAX.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CLIPY_NOJAX=1 \
  python "$HMC/reference/replay_resolution.py" paired "$DATA" tight tight --rounds 48 --workers 3
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m reference.resolution_stream \
  paired physical-resolution.json --tight tight --bands-data "$DATA"
```

## Repeat with two different proposal forces

[Comparison data](physical-pair-checks.json)

The [four-kick schedule](../modax_pe/SCHEDULES.md) evaluates a fresh
physical derivative at each midpoint. The [pilot response](../modax_pe/PILOT-RESPONSE.md)
uses spectral columns from a fixed bank. Both recompute the physical
FP64 spectrum at acceptance. For each run, recompute the original
CLASS model on the same 16 chains sampled every eighth round from
round 129 through 505. This uses 768 physical positions per run.
The groups of positions differ across runs.

| Proposal | Seed | STD of CLASS minus ABCMB log likelihood | SimAll changes | Kish fraction | CPU CLASS seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two live derivatives | 377819 | 0.31474 | 525 | 0.904 | 4,905 |
| One live derivative, four kicks | 621487 | 0.29513 | 518 | 0.916 | 5,983 |
| Fixed pilot response | 876253 | 0.30634 | 504 | 0.908 | 6,272 |

The next entries are reweighted shifts toward CLASS, divided by the
ABCMB marginal standard deviation, with the paired Monte Carlo standard
error in the same units. They describe changing the theory at fixed
points. Independent chains have additional sampling uncertainty.

| Parameter | Two live derivatives | One live derivative, four kicks | Fixed pilot response |
| --- | ---: | ---: | ---: |
| Baryon density | −0.0246 ± 0.0126 | −0.0288 ± 0.0105 | −0.0272 ± 0.0106 |
| Cold matter density | +0.0194 ± 0.0119 | +0.0279 ± 0.0097 | +0.0168 ± 0.0121 |
| h | −0.0195 ± 0.0123 | −0.0283 ± 0.0099 | −0.0173 ± 0.0119 |
| Optical depth | −0.0365 ± 0.0114 | −0.0027 ± 0.0092 | +0.0039 ± 0.0112 |
| Log amplitude | −0.0058 ± 0.0115 | +0.0220 ± 0.0089 | +0.0211 ± 0.0115 |
| Scalar tilt | +0.0366 ± 0.0115 | +0.0282 ± 0.0092 | +0.0333 ± 0.0105 |

The largest absolute shift in this table is 0.0366 posterior standard
deviations. The smaller apparent differences cannot be ranked as
algorithm improvements. The tighter CLASS result above reaches a
larger shift for h on the first sample. The new paired records use
the original CLASS settings only. The maximum component discrepancy
when rescoring the same saved skies is below 5.69e-12. The two new
spectral decompositions close within 6.06e-12.

* Four kicks, [Part 1 of 2](https://drive.google.com/file/d/1MCbHIJFgw9aKc570-swK4uVA7sHnCsCF/view) ·
[Part 2 of 2](https://drive.google.com/file/d/1BZ4aYbPFDfIDgC86RqhT-U91RIsWdQGf/view)
* Pilot response, [Part 1 of 2](https://drive.google.com/file/d/1merz6E8DncxYNYlEfpQk4aQbCW5pfMKO/view) ·
[Part 2 of 2](https://drive.google.com/file/d/1g9DevAKZgP5gq67_r-2P9i_1CPcRl6q-/view)

## Second population of 1,152 retained positions

[Complete measurements](paired-32-resolution.json) ·
[32-chain moving sampler](../modax_pe/ROUND-PIPELINE.md) ·
[Change to the primary power](../projection/MULTIPOLES.md)

These positions come from the original cubic moving FP64 run, seed
728391. The selection uses all 32 chains at rounds 97, 105, …, 377.
Each of the 1,152 positions has a separate baseline and tight CLASS
solve. CLASS took 10,232 and 75,395 worker-seconds respectively.
The tighter run averaged 65.45 s per position with three workers and
a maximum per-worker peak of 1,833 MiB. Worker time sums processes and
differs from elapsed time. The two reweightings had Kish fractions
0.916 and 0.972 respectively. The original sampling covariance and
initial points come from the same pilot family as the other HMC studies.

| Change | Centered RMS of log likelihood difference | SimAll differences |
| --- | ---: | ---: |
| ABCMB to baseline CLASS | 0.29423 | 784 |
| Baseline to tight CLASS | 0.24322 | 1,025 |
| ABCMB to tight CLASS | 0.16668 | 1,010 |

Each entry below is the destination mean minus the source mean in
posterior SD with its paired MCSE. The softmax normalization uses
one common set of 1,152 ABCMB draws for all three estimates.

| Parameter | ABCMB to baseline | Baseline to tight | ABCMB to tight |
| --- | ---: | ---: | ---: |
| Baryon density | −0.02671 ± 0.00822 | −0.01201 ± 0.00698 | −0.03872 ± 0.00478 |
| Cold matter density | +0.01743 ± 0.00935 | +0.04300 ± 0.00748 | +0.06042 ± 0.00581 |
| h | −0.01859 ± 0.00919 | −0.05767 ± 0.00734 | −0.07626 ± 0.00584 |
| Optical depth | −0.01580 ± 0.00823 | +0.01454 ± 0.00656 | −0.00126 ± 0.00526 |
| Log amplitude | +0.00115 ± 0.00817 | +0.01740 ± 0.00649 | +0.01855 ± 0.00512 |
| Scalar tilt | +0.02796 ± 0.00923 | −0.08588 ± 0.00796 | −0.05792 ± 0.00519 |

The tight reference moved the Hubble mean by −0.04752 km/s/Mpc
relative to the moving ABCMB sample. The TT and TE attributions
were −0.03304 and −0.04387 SD respectively. The combined effect of
EE, Commander and SimAll was about +0.00065 SD. The sign agrees with
the −0.06581 SD result from the earlier 768 positions. The change
from baseline to tight CLASS is itself resolved. Matching the
baseline chain means alone would obscure this difference.

The reproduction commands above apply to the new paired directory
with `--rounds 36`. This is a re-evaluation of sampled positions.
The independent CPU posterior uses the original CLASS resolution.
No tight CLASS posterior chain was used for the table.

Baseline CLASS inputs and outputs

[Part 1 of 2](https://drive.google.com/file/d/1bt0VVeoGTHECGQzvjrpwYZUWxJa0r-a_/view) ·
[Part 2 of 2](https://drive.google.com/file/d/14yqv80aH-2kDUrtp8g8DpeGHeMVLQ5kj/view)

[Tight CLASS companion and matched band analysis](https://drive.google.com/file/d/16DdyyGb7DvH10D_g5rlUGt8bGKXPIz6_/view)
