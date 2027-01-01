# What the five-field output changes in a Planck fit

[Corner plot](https://drive.google.com/file/d/1rFCouZwVK810-m-rrDokfxoxGD8f3s13/view) · [CLASS comparison](https://drive.google.com/file/d/1N6JHYtoLNqD2Ss5qO5veH5N6_gZW4Z0K/view) · [All retained draws](https://drive.google.com/file/d/1tACAbRMowUP4aq2qThEor0oTzePlopXO/view) · [Paired estimates](observer-effect.json) · [Samplers](INFERENCE.md)

The five-field observer is worth keeping. The original 164-mode controller
with the observer reached **31.90 proposals/s** on a Tesla T4. With the
earlier 25-field history the rate was 30.17. The same-position replay
estimates the effect on the posterior means much more closely
than the separate Markov chains. Changing the early step cap produces a
larger numerical effect and another throughput gain. These are separate
choices in the [launcher](planck2018.sh).

[Run metrics and checks](direct-chains.json) · [Computation](optics_chains.py)

## Timing and scope

The runs use flat LCDM with a uniform prior on $h$ and 21 Planck nuisance
parameters. Each uses lensed spectra, Plik TTTEEE, Commander TT and
the original SimAll EE table, without reconstruction. The numerical
target uses FP32 perturbation stages, FP64 background and observation
clocks, and mixed projection products. Each [split HMC](SPLIT.md)
round evaluates a new physical Boltzmann solution for each of 32
positions. The proposal reuses 16 pilot Jacobians. A multiple-try
transition updates 18 foreground amplitudes. See the [separate live
gradient experiment](SHARED-STEPS.md#matched-sensitivity-results-on-a-single-t4)
for the cost of recomputing the physical Jacobian.

| Profile | Warm s/round | Proposals/s | Sampling s | Forward wall s | Min joint bulk ESS/wall s |
|---|---:|---:|---:|---:|---:|
| weighted164, 25 fields | 1.0605 | 30.17 | 411.55 | 852.73 | 6.95 |
| direct164, 5 fields | 1.0032 | 31.90 | 383.67 | 924.60 | 6.46 |
| combined164, 5 fields and growth cap | 0.9131 | 35.05 | 346.51 | 752.98 | 7.11 |
| combined164, plus hydrogen Rodas5P | 0.8594 | 37.24 | 329.69 | 721.10 | 7.47 |

Warm times use the median of eight-round block times after discarding
the first block. For direct164 the median after discarding the entire
64-round metric adaptation was 1.0055 s. The four sessions had the same
seed, origin, pilot input and initial metric. They ran on different T4
assignments. The [fixed-position replay](growth-t4.json) isolates the
two algorithmic changes on one board. Its 16-row evolution plus projection
and score time fell from 343.28 to 303.56 ms with the five-field output,
then to 246.89 ms with the early step rule. The gradient timing on eight
rows is a different measurement.

The direct164 startup took 533.64 s through the start of the first
block. Host setup took 145.06 s. Force and scan compilation took
27.66 and 68.44 s. The kernel cache hit for the two later systems and
missed for the pre-fluid image. The new image was identical to the
offline build by SHA-256. Its build is in the wall measurement. The
separate cold build of that image took 219.77 s. Adding that number
to the measured wall time would count it twice. All runs reused the
pilot bank. Rebuilding the bank, data download and postprocessing
are outside the table.

The 48 blocks plus checkpoint gaps covered 390.89 s. Of 720 queued host
requests, 446 were ready when needed. The host work summed to 339.02 s
with 35.40 s of exposed host wait. Sampled GPU utilization over the
block interval averaged 82.7% (median 92%, 1,485 observations). This
counter measures kernel activity and cannot estimate useful FLOP/s.
Sampled peak usage was 4,869 MiB and peak JAX allocation was 2.95 GB.
The separate reversal check brought elapsed runtime to 931.41 s.

## Constraints from direct164

The table uses 288 retained rounds per chain after a 96-round burn-in.
It retains repeats. The intervals are empirical 16th and 84th percentiles.
The MCSE column refers to the posterior mean.

| Parameter | Mean | SD | Central 68% | MCSE | Bulk ESS |
|---|---:|---:|---:|---:|---:|
| $\omega_b$ | 0.0223446 | 0.0001525 | 0.0221920 to 0.0224935 | 0.00000184 | 6907 |
| $\omega_c$ | 0.120188 | 0.001366 | 0.118826 to 0.121548 | 0.0000158 | 7459 |
| $H_0$ (km/s/Mpc) | 67.261 | 0.609 | 66.651 to 67.879 | 0.00711 | 7316 |
| $\tau$ | 0.05461 | 0.00766 | 0.04703 to 0.06210 | 0.0000950 | 6393 |
| $\ln(10^{10} A_s)$ | 3.04491 | 0.01578 | 3.02940 to 3.06054 | 0.000196 | 6453 |
| $n_s$ | 0.96371 | 0.00438 | 0.95934 to 0.96808 | 0.0000548 | 6391 |

Across all 27 parameters the maximum rank-normalized split R-hat was
1.00316 or less. The minimum bulk and tail ESS were 5,969 and 4,839.
There were 9,943 accepted HMC transitions of 12,288 and 12,058 accepted
foreground updates. Removing lowE from the energy at identical proposals
and uniform deviates changed 2,912 decisions. The [endpoint replay](endpoint_balance.py)
reconstructed all original decisions. On 256 fresh reverse paths the
maximum log ratio discrepancy was below $1.82\times10^{-12}$, with
zero changed lowE bins or acceptance decisions. Replaying the approximate
kick at 1,536 positions reproduced the saved active force to an absolute
maximum of $2.47\times10^{-13}$.

In a separate CPU process, Cobaya rescored 3,152 identical input
spectra and nuisance vectors. The largest absolute differences were
$7.28\times10^{-12}$ for Plik, $8.53\times10^{-14}$ each for Commander
and SimAll, and $8.00\times10^{-15}$ for the prior. Both adapters use
clipy. This comparison tests the interface and arithmetic. It cannot
validate the underlying likelihood implementation independently.

The mean offsets relative to the original CLASS chain were -0.0649 and
-0.0848 posterior SD for $h$ and $n_s$, or -2.77 and -3.49 pooled MCSE.
[Resolution effects](PROFILE-EFFECTS.md) matter at this level. This run
alone does not establish agreement at the Monte Carlo precision.

## Separating observer arithmetic from trajectory divergence

The [analysis](observer_effect.py) verifies the common random keys, initial
positions and metric. It uses 32 pairs of retained chain means to estimate
the standard error of each paired shift. The empirical metric is fitted
across chains during adaptation, so the between-pair standard error is
descriptive. All chains use the ordinary Kvaerno3 thermal history here.

| Change | Parameter with largest absolute sampled shift | Shift in baseline SD | Paired SE in baseline SD | Fixed-bank shift in bank SD |
|---|---|---:|---:|---:|
| Save five fields, standard ceiling | $n_s$ | -0.01027 | 0.00770 | -0.000011 |
| Apply the growth ceiling to five fields | $\omega_c$ | -0.02067 | 0.00673 | +0.002245 |

At identical starting positions, the maximum absolute Plik difference
caused by changing the observer alone was 0.000153. The first changed
HMC decision occurred in round four. Subsequent positions differed,
and 907 of 9,216 production decisions differed. These flags cannot be
interpreted as 907 scoring errors at fixed inputs.

For 1,152 common positions the observer changed the centered total
log likelihood by 0.000144 RMS and one SimAll score changed. The largest
of six absolute reweighted shifts was 0.000011 bank SD. The growth cap
changed the centered score by 0.02440 RMS and three SimAll scores changed.
Its largest absolute estimated shift was 0.00368 bank SD. These are
finite-bank estimates with sampling uncertainty.

## Reproduction

[Sampling revision](https://github.com/irosphis/ABCMB/tree/33fb0bd4d0882df17f074c282a2177379b722be9/research/planck/hmc) · [Setup and inputs](RUN.md)

The listed revision produced the raw chains. Use the checkout containing
this page for the launcher and analysis. The older plotting code lacked
the direct164 caption and could fail after saving the chain. The archive
README gives the exact sampling command for the pinned revision.
Extract each comparison archive into its own directory. Set PYTHONPATH
to include both research/planck/hmc and research/planck/hmc/reference.

~~~bash
bash "$HMC/modax_pe/planck2018.sh" direct164 "$INPUTS" "$WORK" --install
python -m modax_pe.observer_effect effect.json "$WEIGHTED" "$DIRECT" "$COMBINED"
python -m modax_pe.optics_chains reports.json "$DIRECT"
~~~

## Direct164 data

Extract all five private ZIP files into one directory. Verify the 201
files with `sha256sum -c MANIFEST.sha256`. The single-run summary matches
the direct row in the multi-run reduction except for `relative_to_first`,
which depends on the other runs. Other data sets are linked from the
[comparison page](INFERENCE.md).

| Archive | Bytes | SHA-256 |
|---|---:|---|
| [Part 1](https://drive.google.com/file/d/15GbiSoIq5wxl5gsal1oCF0jeKYSPAOOH/view) | 87575285 | `128c1d50f512c965c8bf136e68895e658836528dd7f79d5b6fa2621762cc23bd` |
| [Part 2](https://drive.google.com/file/d/1Q06c0Xfp6pnvA75lafSpRGaziMi9ihQv/view) | 92422043 | `c336e71f827550e08a60b3a4decbf5b586f990d640464840660453965c35c32a` |
| [Part 3](https://drive.google.com/file/d/1Qqd-ey__0-wKa0pCn4ApPifeiHsj__bx/view) | 88379713 | `1180c46c8c3005c4170ad93e58aa3e0637a7753d59369280f0a173d20d00ff53` |
| [Part 4](https://drive.google.com/file/d/1AQBX9UO9J1Pd6eFAcySDeWM0cpF73F1L/view) | 88424718 | `6abb701d92cf190f50a7e33e46601c2f485c804e1fdd4511fe4466d4277ccfd6` |
| [Part 5](https://drive.google.com/file/d/1pmk9cZ0VSAQcFTbHEtOXDJlfquaPw-vr/view) | 68800399 | `9a850d51c1ecf8ae555b57fdbc20890d172af48f8bc3ead046fa3c3d0e1210a0` |
