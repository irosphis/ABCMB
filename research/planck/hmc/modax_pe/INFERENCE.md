# Split-HMC inference with the five-field observer

[Binary step comparison](BINARY-HMC.md) · [64-chain result](WARP.md#t4-observer-results-at-164-modes) · [Observer-only comparison](OBSERVER.md) · [Five matched sessions](combined-chains.json) · [Sampler](SPLIT.md) · [Full live gradients](BAND-HMC.md) · [Run instructions](RUN.md)

| Host chemistry | Posterior | CLASS overlay | All retained draws |
|---|---|---|---|
| Kvaerno3 | [Corner](https://drive.google.com/file/d/18LR49MhKtO1CUkhoA79FG03u5srKTyn9/view) | [PDF](https://drive.google.com/file/d/1Y-Yy_HazQDcfdlQJHvZ0sz_kJ8tcTjZ9/view) | [CSV](https://drive.google.com/file/d/15xVIMgjfRUCo9KxFwtI-TU6rOERrC6K8/view) |
| Hydrogen Rodas5P | [Corner](https://drive.google.com/file/d/103NFAuHA2HiiZkXiDGev31-YFVyDWu2x/view) | [PDF](https://drive.google.com/file/d/1ryOA5WgC-97N9cV9SB5D2BCpXpD3QXGc/view) | [CSV](https://drive.google.com/file/d/1UEInWEaY3ynKG4YpNsKkZ3N8GNeu2o6d/view) |

[Paired estimates and CLASS resolution effects](PROFILE-EFFECTS.md) compare these runs with the 200-mode and weighted controls.

## What was sampled

Each run fits the full Planck 2018 Plik TTTEEE, Commander TT and SimAll EE
likelihoods with lensed spectra. Lensing reconstruction is off. Both the
ABCMB runs and the separate CLASS chain use the same [flat LCDM inputs
and priors](../reference/README.md), including a uniform prior in $h$.
The six cosmological parameters and three calibration parameters move
together. A separate [conditional update](MULTIPLE-TRY.md) considers
512 candidates for the other 18 nuisance parameters.

One round means 32 physical proposals followed by 32 foreground
updates. The BlackJAX integrator state is used in a custom one-step
split-HMC kernel at angle $\pi/2$. A fixed response made from 16
physical Jacobians and a one-bin lowE secant generate proposals. The
score depends on the current position. The Metropolis test uses a new
Boltzmann solution, all three component likelihoods including the
original integer-index lowE table, priors and coordinate Jacobians.
There is no fresh full spectral Jacobian in this timing. For the cost
of computing three new physical gradients per chain and round, see
[the live-gradient schedule](BAND-HMC.md).

The numerical target uses [164 physical wave numbers](GROWTH-GUARD.md).
Only the five source fields needed by the value path leave the ODE
kernel. The guarded step size before the first output depends on mode,
time and the next output. The [compact projection](../projection/COMPACT.md)
borrows settings from DISCO. ABCMB retains HyRex, its own perturbation
equations and its physical switches. Chemistry stays FP64. Perturbation
evolution and parts of the projection use FP32. See the linked run record
for precision by stage, exact knots, package versions and hashes.

## End-to-end cost on a Tesla T4

Every arm used 32 chains, seed 728391, 384 rounds and 96 discarded
rounds, retaining 9,216 draws. Adaptation ends after 64 rounds.
These are separate sessions. The timing differences reflect both
algorithm and machine variation. The two observer rows differ in
[hydrogen integration](THERMAL-RODAS.md) alone.

| Schedule | Warm s/round | Proposals/s | Active s | Forward wall s | Min bulk ESS/wall s |
|---|---:|---:|---:|---:|---:|
| Earlier time projection | 1.5983 | 20.02 | 613.5 | 1054.3 | 5.40 |
| Compact projection | 1.1977 | 26.72 | 458.1 | 886.5 | 6.72 |
| Weighted 164 | 1.0605 | 30.17 | 411.5 | 852.7 | 6.95 |
| Observer, Kvaerno3 | 0.9131 | 35.05 | 346.5 | 753.0 | 7.11 |
| Observer, hydrogen Rodas5P | 0.8594 | 37.24 | 329.7 | 721.1 | 7.47 |

Warm times are synchronized block medians divided by eight.
Forward wall includes model setup, compilation in the running process,
warmup and all checkpoints. The two observer sessions used 65.2 and
64.7 s for scan compilation, 26.5 and 26.3 s for force compilation,
and 139.2 and 125.2 s for host setup. These events can overlap other
work. Reversal added 7.57 and 6.21 s. Both reached 4,869 MiB in sampled
GPU usage, with a peak JAX allocation of 2.95 GB. Host work over 768
calls fell from 309.7 to 248.9 s. The exposed waits were 33.21 and
14.83 s. Respectively 441 and 586 of 720 queued groups were ready.

Both sessions reused a 421.17 s pilot and staged CUDA images. On the
separate cold compiler host the relevant three image builds took
240.98, 71.93 and 24.24 s. The full eight-image development build took
1,123.48 s. Counting the pilot and just the three builds once would
give about 1,511 and 1,479 s, respectively, by addition. These are
cost estimates across sessions. Data installation, the independent CPU
chain, analysis and downloads are separate.

## Diagnostics and posterior

| Metric | Kvaerno3 | Hydrogen Rodas5P |
|---|---:|---:|
| Accepted physical moves of 12,288 | 9,866 | 9,881 |
| Accepted foreground moves | 12,072 | 12,067 |
| Changed decisions if lowE were removed | 2,811 | 2,834 |
| Maximum rank R-hat over 27 parameters | 1.00495 | 1.00369 |
| Minimum bulk ESS | 5,354 | 5,384 |
| Minimum tail ESS | 5,046 | 4,958 |
| Maximum absolute CPU rescore difference | 6.83e-12 | 6.37e-12 |

Each CPU rescore used 3,152 saved skies in a separate Cobaya process
with the same clipy code. It checks the interface. The independent
CLASS chain also uses the same likelihood implementation. The raw
comparison below uses the original CLASS resolution. Reported errors
are posterior standard deviations. Brackets contain equal-tail
16th and 84th percentiles. The last column compares the hydrogen arm
with CLASS in combined Monte Carlo standard errors.

| Parameter | Kvaerno3 | Hydrogen Rodas5P | Hydrogen 68% | Difference, MCSE |
|---|---:|---:|---:|---:|
| $\omega_b$ | 0.0223454 ± 0.0001529 | 0.0223453 ± 0.0001533 | [0.0221914, 0.0224960] | +0.12 |
| $\omega_c$ | 0.120160 ± 0.001368 | 0.120169 ± 0.001371 | [0.118773, 0.121526] | +1.93 |
| $H_0$ (km/s/Mpc) | 67.2732 ± 0.6096 | 67.2698 ± 0.6114 | [66.6618, 67.8912] | −2.17 |
| $\tau$ | 0.05465 ± 0.00768 | 0.05463 ± 0.00768 | [0.04703, 0.06209] | +1.21 |
| $\ln(10^{10} A_s)$ | 3.04483 ± 0.01584 | 3.04485 ± 0.01583 | [3.02924, 3.06065] | +1.28 |
| $n_s$ | 0.963775 ± 0.004362 | 0.963714 ± 0.004399 | [0.959385, 0.968059] | −3.39 |

The tilt discrepancy is 0.083 posterior SD and exceeds three MCSE.
A [paired resolution study](BANDED-CHAINS.md#the-residual-against-class)
found a comparable change from tightening CLASS alone on a different
sample. These runs do not establish agreement at the level of Monte
Carlo error for every parameter.

## Testing the offset on the actual hydrogen chain

[Paired means for all 27 parameters](observer-class-paired.json) ·
[Estimator](../reference/paired_means.py) · [CLASS driver](../reference/paired_optics.py)

For the hydrogen Rodas5P sample above, CLASS recomputed the full
lensed theory and the likelihood at every eighth retained point of
each chain. All 1,152 positions were distinct. Define
$w_i=\exp(\ell_i^{\rm CLASS,base}-\ell_i^{\rm ABCMB})$ and estimate
the change of measure using

$$
\widehat\Delta_q = \frac{\sum_i w_i q_i}{\sum_i w_i}
                    -\frac{1}{1152}\sum_i q_i .
$$

Add this estimate to the mean of all 9,216 ABCMB draws. Compare the
prediction with a different, independently sampled CLASS base chain
under the same prior. Jackknife the prediction by removing one complete
ABCMB chain from both terms at once. The final error includes Monte
Carlo uncertainty in the independent reference. The two middle columns
are in ABCMB posterior standard deviations. The first column gives the
unadjusted difference, also in posterior standard deviations.

| Coordinate | ABCMB minus CLASS | Estimated shift to CLASS | SE of shift | Adjusted residual in pooled MCSE |
|---|---:|---:|---:|---:|
| $\omega_b$ | +0.00259 | +0.01742 | 0.01004 | +0.80 |
| $\omega_c$ | +0.04537 | −0.04531 | 0.00842 | +0.003 |
| $h$ | −0.05094 | +0.05677 | 0.00847 | +0.23 |
| $\tau$ | +0.02944 | −0.00704 | 0.00832 | +0.81 |
| $\ln(10^{10} A_s)$ | +0.03017 | −0.00454 | 0.00720 | +0.95 |
| $n_s$ | −0.08346 | +0.09560 | 0.00851 | +0.47 |

The raw difference and the shift have opposite signs for tilt.
The adjusted residual is +0.01213 posterior SD. All six adjusted
residuals are below one pooled MCSE. The largest across all 27 is
2.21 for the 100 GHz dust amplitude. This checks whether the measured
likelihood differences explain the chain offset. Only the original,
unadjusted sample is shown in the corner plot.

The mean CLASS minus ABCMB score was 0.20489. The centered RMS was
0.29084 and the weight-only Kish fraction was 0.92164. The three
component standard deviations were 0.28934, 0.00556 and 0.00372.
SimAll changed at 777 positions. This result refers to CLASS base.
The [independent resolution calculation](PROFILE-EFFECTS.md) uses
a different set of positions.

Extract the following archives into one directory, verify the
manifest and run the estimator from the pinned CPU environment.

~~~bash
sha256sum -c MANIFEST.sha256
python -m reference.paired_means class-base analysis check.json
cmp check.json paired-means.json
~~~

| Archive | Bytes | SHA-256 |
|---|---:|---|
| [Part 1](https://drive.google.com/file/d/1SXQ4SkDHGoaAKsMhu0l7VZCOLXBSLoTl/view) | 86337911 | `dab93f587ce23ad3c804dcf6845b65a6fff3d2fe21cfd8ab311a886fa44372ff` |
| [Part 2](https://drive.google.com/file/d/1zTlMr9yIjmOZsNRPaM4cHcyrdMq4oTR-/view) | 88359035 | `ca0313eb61eb8c2032ffbff9f4754b2c8cbc24f2ba6023e46398544552b6a6fd` |
| [Part 3](https://drive.google.com/file/d/1D1gJ0vx26_LJyiA2D_oMsLyaawGN3Lv0/view) | 4944802 | `afd9880b4d62d8173dd776e39c8358622bb6d209211ec6e95d8958161ecb023b` |

## A one-ULP return error

[Stored and fresh ratios](endpoint-balance.json) · [Independent density check](endpoint_balance.py) · [Thermal input pairs](thermal-neighbours.json)

For this one-step proposal it is possible to check the transition
without integrating backward. Write $u=L^{-1}(x-c)$, $v=L^{-1}(y-c)$,
$C=\cos\epsilon$, $S=\sin\epsilon$. For a fixed frame and the kick
$F(x)$ at the current state, the required innovation is

$$
 p_{xy} = (v-Cu)/S - (\epsilon/2)(L^T F(x)+u).
$$

The proposal log density is $-\|p_{xy}\|^2/2-\log|\det(SL)|$ up to
an additive constant. Since $|S|=1$, the map is nonsingular. Swapping
$x$ and $y$ yields $p_{yx}$ using the actual stored force at $y$.
Both evaluations condition on the same foreground state and metric.
Recomputing $\log\pi(y)-\log\pi(x)+\log q(x|y)-\log q(y|x)$
reproduced all 24,576 decisions. The maximum ratio discrepancy was
$2.35\times10^{-13}$. This identity applies to the one-step sampler
only. The prior Jacobian remains part of $\log\pi$.

A **fresh reverse solve** is a different diagnostic. All 256 Kvaerno3
paths returned within $2.28\times10^{-12}$ in log ratio. For hydrogen
Rodas5P, one of 256 paths returned with $\omega_b$ lower by a single
FP64 interval. At round 382, chain 22, Plik changed by 0.00011711,
Commander by 0.00014016 and SimAll by zero. The kinetic contribution
was 0.00123868 in the same direction. The resulting log ratio error
was 0.00149595, equivalent to 0.00134610 in acceptance probability.
No saved decision changed in this comparison.

[Replaying the two adjacent inputs](thermal_neighbours.py) with duplicates
on an AMD EPYC 9V74 CPU gave a change of $7.83\times10^{-8}$ in
$\ln a_{\rm rec}$ with the hydrogen solver versus $7.82\times10^{-14}$
with the control. The first changed 1,033 entries of the transmission
table after conversion to FP32. Neither changed the encoded starts or
cuts. This demonstrates sensitivity before the perturbations. A CPU
replay alone cannot identify every GPU contribution. Use the Kvaerno3
row as the more stable reference for reversibility studies.

## Reproduce

The [launcher](RUN.md) checks the Planck data, positions and pilot bank.
Run the second arm in a separate work directory.

~~~bash
bash research/planck/hmc/modax_pe/planck2018.sh combined164 "$INPUTS" "$WORK/a" --install
bash research/planck/hmc/modax_pe/planck2018.sh combined164 "$INPUTS" "$WORK/b" --thermal-rodas hydrogen --install
~~~

Extract the two private bundles into separate directories. Use the
pinned environment and the module search path in the run instructions.
The single-run reports reproduced the corresponding entries in the
five-way JSON after omitting the comparison with the first session.
Both archives passed SHA-256 verification, with 198 and 199 manifest
entries. The pilot is included. Install the ESA likelihood data separately.

~~~bash
(cd a && sha256sum -c MANIFEST.sha256)
(cd b && sha256sum -c MANIFEST.sha256)
python -m modax_pe.optics_chains results.json a b
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.endpoint_balance audit.json a/out/stream b/out/stream
cmp audit.json b/results/endpoint-balance.json
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.thermal_neighbours b/out/stream thermal.json
~~~

### Kvaerno3

[Source](https://github.com/irosphis/ABCMB/tree/811cbcd1401b015f0c086cf5e9d084bb6173cdab/research/planck/hmc)

| Archive | MB | SHA-256 |
|---|---:|---|
| [Part 1](https://drive.google.com/file/d/1ZkuTYq_aUJdTq8jcQZrBnE0oRXXesZB9/view) | 87.51 | `de77aef907cb853f80c2313f72ba55ef131396b283459d34fbc9f454f72703c9` |
| [Part 2](https://drive.google.com/file/d/1CLIHo-joOyfaRKHRK1Ws7g5iFArQOO2a/view) | 92.42 | `a1e22bd8761945106ea9d3a56957901b83f6dcc1e4c6aa9be829b27eb6ade5e1` |
| [Part 3](https://drive.google.com/file/d/1ovz7oEEfvife_EDaCRzWiGWyGerawPRw/view) | 88.38 | `2777487e114980b80064140b16c69f970ba01a47fab7d4494bc9a60c9b26cb71` |
| [Part 4](https://drive.google.com/file/d/1eS1F9DK8DTPb3Tk4X3tnnbiazN6WxyCq/view) | 88.43 | `1d2108aea8ff192faece389088108726123efb2aa4de92f5d4f9f745e2b9567c` |
| [Part 5](https://drive.google.com/file/d/1onioqGUe9cJy3SBhULTFen8DpSRT6jV0/view) | 68.80 | `59a3c98456d4e0a3786652dca31e1bdf93632b144a68cb88ebdb666c188ed7b3` |

### Hydrogen Rodas5P

[Source](https://github.com/irosphis/ABCMB/tree/208527b8b86adc91a18c57fcbdae903744cfcd4a/research/planck/hmc)

| Archive | MB | SHA-256 |
|---|---:|---|
| [Part 1](https://drive.google.com/file/d/1y6Ey8AWPI63wZhZXI17c-KwDFu-HuRym/view) | 87.55 | `f1d40f263e484ae2fcca2da96255b28866eb1f1d78611adfd928ec9f91848af8` |
| [Part 2](https://drive.google.com/file/d/1R94DOAwrOYQr3SnBZQnuhWnL445PSf08/view) | 92.42 | `e5d8b931f0a425cb32929126b74d4b2835c7178f90e47823397acd1220d0ff3b` |
| [Part 3](https://drive.google.com/file/d/11JEpXureuj3K3ax6cUffuLErgcOSewvm/view) | 88.38 | `a25240486bbad3fd19a029c5d87478372cb8381ee0d93b1850b0c2d0b5f85a63` |
| [Part 4](https://drive.google.com/file/d/1Fq-tpx61rYpdKGCFIml_yOVY8-P9bRq8/view) | 88.43 | `c3bbc068919ecb01bb2b8c02cd584071186c99a421ed725ebe133969e7c80664` |
| [Part 5](https://drive.google.com/file/d/1NnPAOpOwtnoEmDR3AMDAc6yCMzXx9qQz/view) | 68.80 | `e18bedd6bf87372c6cb371df01345cdd4b99695d1ba3009569d7b98c8b71c5ca` |
