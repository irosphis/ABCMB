# Eight-chain Planck 2018 posterior with ABCMB and modax

[Protocol](ENSEMBLE.md) · [Recorded diagnostics](planck-t4.json) ·
[Likelihood and model settings](../reference/README.md) ·
[Independent CLASS calculation](../reference/CLASS-HMC.md)

## Result and scope

On a Tesla T4, eight chains of 2,048 transitions took 4,859.85 s from
sampler initialization, or 5,120.09 s when charging the complete setup
cost of the reused pilot expansion. Both figures exclude provisioning,
installation, independent control jobs and postprocessing. Removing the
first 512 transitions of each chain gives 12,288 draws. The six physical
means differ from the independent CPU CLASS chains by at most 1.087
pooled Monte Carlo standard errors. A separate matched-position
estimate detects a small tilt offset. Interpret the numerical comparison
below together with these chain statistics.

The numerical target is flat LCDM with a uniform prior on h, the full
Plik TTTEEE, Commander TT, original SimAll EE and 21 foreground and
calibration parameters. Spectra are lensed. There is no lens
reconstruction here. This is the project's own linear-matter
specification. The posterior does not reproduce every assumption of
the Planck collaboration's published chains.

The GPU solver ran at [3a3aee83](https://github.com/irosphis/ABCMB/tree/3a3aee8322bb17839dfd930f475dd37b82667111/research/planck/hmc/modax_pe).
Every proposed endpoint gets a fresh CPU HyRex history, ABCMB with
modax Rodas5P FP64 integration, moving mixed-precision optics and
the complete JAX likelihood. The **proposal** uses a fixed quadratic
expansion, five HMC steps at 0.285, and a subsequent conditional
foreground update. The physical derivative is not integrated at every
step of this proposal. For the latter experiment see [direct HMC](STREAM.md).
Both CPU and GPU scores ultimately use clipy.

## Marginal constraints

Columns show posterior mean and SD, the Monte Carlo standard error
of the modax mean, rank-normalized split diagnostic, bulk and tail
effective sample sizes and first-lag correlation. The MCSE column
has the same units as its row. The final column uses the independent
four-chain CPU run.

| Parameter | ABCMB modax | MCSE | R-hat | Bulk | Tail | Lag 1 | CLASS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1000 omega_b | 22.347 ± 0.152 | 0.00193 | 1.00098 | 6223 | 8386 | 0.312 | 22.345 ± 0.152 |
| omega_c | 0.120073 ± 0.001378 | 0.0000181 | 1.00045 | 5790 | 8383 | 0.365 | 0.120107 ± 0.001377 |
| H0 in km/s/Mpc | 67.317 ± 0.612 | 0.00811 | 1.00080 | 5691 | 7887 | 0.371 | 67.301 ± 0.612 |
| tau | 0.05448 ± 0.00782 | 0.0000994 | 1.00038 | 6169 | 7229 | 0.307 | 0.05440 ± 0.00779 |
| ln(10^10 As) | 3.04420 ± 0.01610 | 0.000215 | 1.00011 | 5599 | 7076 | 0.333 | 3.04437 ± 0.01597 |
| n_s | 0.96404 ± 0.00440 | 0.0000586 | 1.00182 | 5637 | 7605 | 0.366 | 0.96408 ± 0.00449 |

Over all 27 parameters the maximum R-hat is 1.001824, the minimum
bulk ESS is 3,774 and the minimum tail ESS is 5,902. The largest
mean difference relative to CLASS is 2.32 pooled MCSE for the
100 GHz point-source amplitude. The maximum absolute difference in a
cosmological correlation is 0.01017 or less. Across the independent
CUDA and modax chains the six means differ by at most 0.876 pooled
MCSE and 0.0181 posterior SD. The maximum correlation difference is
0.02124 or less. All 27 intervals and normalized differences are
available in the numerical record. Quantiles are ordered 2.5, 16, 50,
84, 97.5 percent.

## Acceptance and cost

The sampler accepted 15,155 of 16,384 main proposals (92.50%) and
14,420 conditional foreground updates. No fallbacks occurred. The
largest absolute main log ratio was 1.834 or less. The CPU replay
reconstructed every main and foreground decision, with maximum
absolute log-ratio errors below 6.64e-13 and 1.60e-10. On removing
the raw SimAll contribution from the main decision while holding the
proposal and draws fixed, 3,657 decisions change. A sample of 344
spectra including the initial conditions was available for the
separate CPU replay of the component scores.

| Warm stage | Seconds per batch of eight |
|---|---:|
| Generate trajectory | 0.1612 |
| CPU background and transfer | 0.3096 |
| Perturbations | 0.8370 |
| Projection | 0.8065 |
| Score | 0.0219 |
| Endpoint correction | 0.0004 |
| Conditional foreground update | 0.0535 |
| Wall time including dispatch gaps | 2.1984 |

Initialization took 259.06 s. The first two rounds cost 77.03 and
24.72 s, excluded from the warm mean. Throughput was 3.639 proposals/s
warm and 3.371 proposals/s including initialization. The minimum
cosmological bulk ESS/s was 1.152, and the minimum across the 27
parameters was 0.777, using total sampler time. The JAX peak was
1,729.3 MiB and the board was observed at up to 4,887 MiB. The maximum
sampling interval for board telemetry was 0.324 s.

The matched 96-round CUDA and modax prefixes on the same T4 take
2.8413 and 2.2328 s per eight-chain round, excluding two startup
iterations. The modax throughput is 27.25% higher. The perturbation
stage alone falls from 1.5011 to 0.8425 s. Both accepted 711 of 768
main proposals. Four main and five foreground decisions differ with
the shared random keys. After the first round a changed spectrum can
affect the foreground draw even when the acceptance decisions agree.

## Identical-position comparisons

Each line recomputes the complete score at 384 distinct posterior
positions. Times average the last 46 of 48 eight-position batches.
All use the same mixed projector. This experiment isolates a change
in integration or background coefficient representation. The CUDA
comparison also changes the early-time step policy.

| Implementation | Evolution, s | Total, s | Reference for difference | Max abs log likelihood change | Changed lowE scores |
|---|---:|---:|---|---:|---:|
| Cooperative CUDA | 1.50231 | 2.63289 | — | — | — |
| Compact FP64 | 1.59973 | 2.63014 | — | — | — |
| Reduced late equations FP64 | 0.83320 | 1.95464 | CUDA | 0.009001 | 0 |
| Same reduced evaluation | 0.83320 | 1.95464 | Compact FP64 | 1.76e-8 | 0 |
| Compact FP32 | 0.50610 | 1.63094 | Compact FP64 | 0.08801 | 7 |
| 60-channel FP64 table | 1.6074 | 2.7272 | Compact FP64 | 0.007301 | 0 |

The reduced FP64 reader was selected before any of the new chains
started. It carries exactly frozen fields as constants and shortens
the last two systems to 34 and 7 evolving components. The largest
of the six reweighted mean changes from CUDA to that reader is under
0.001 SD. FP32 in this table uses the complete state. It is tested
only as a control. Single precision can affect table lookup even with
similar marginal estimates. Expanding the eight input fields to the full
60-column background changed evolution time by only about 0.5%.
Most of the total time difference for that pair was in projection,
which used the same algorithm. The data do not establish a speed
advantage for either coefficient representation at this width.

An independent CPU Cobaya process rescored the 2,360 saved physical
positions across the sampler, the short control and all five paired
runs. Maximum absolute differences for Plik, Commander, SimAll and
the normalized prior were below 5.92e-12, 8.53e-14, 8.53e-14 and
7.11e-15 respectively. This tests identical input skies through the
two clipy interfaces. It is separate from changing the theory solver.

At the same 384 points CLASS minus the selected modax reader has
a centered RMS log likelihood difference of 0.31104 and a maximum
absolute difference of 1.1769. The RMS is dominated by Plik.
266 lowE scores change. The reweighted tilt shift is +0.06864 ±
0.01552 posterior SD. The independent chain difference is +0.00967 ±
0.02502 in the same units, 2.00 combined MCSE from this paired estimate.
The uncertainty combination is approximate. These are separate
estimates of the same difference. Their tension warrants keeping the
matched [resolution test](../reference/RESOLUTION.md) distinct from
the HMC mixing diagnostics. Neither a high acceptance fraction nor
the visual agreement of two contour plots rules out a small spectral
bias.
