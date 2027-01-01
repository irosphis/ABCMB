# Planck 2018 with a banded projection and 164 physical modes

[Reproduce the chains](RUN.md#compact-projection-profiles) · [Numerical profile](EVOLUTION-BUDGET.md) · [Physical transfer](../projection/COMPACT.md) · [Sampler](SPLIT.md) · [Run records](banded-chains.json) · [CLASS resolution](optical-resolution.json)

## Target and transition

The data vector uses full Plik TTTEEE, Commander TT and the original
SimAll EE table. The spectra include CMB lensing. The lensing
reconstruction likelihood is off. All three runs use the same six
flat ΛCDM coordinates, uniform prior in $h$, 21 foreground and
calibration coordinates, likelihood normalization, priors and
[physical settings](../reference/README.md). We use ABCMB with
HyRex, a linear matter spectrum and JAX clipy. The independent CPU
chain uses CLASS and HyRec with the same specified physical inputs.
The shared likelihood implementation makes the CPU rescoring test
an interface check.

These are fixed-duration split-HMC transitions, with BlackJAX
integrator states and a custom proposal and correction. One round
generates one new direct physical spectrum for each of 32 chains.
The proposal moves six cosmological and three calibration
coordinates, with one step at angle $\pi/2$. A frozen response
built from physical Jacobians at 16 pilot positions supplies the
approximate force. A one-bin lowE secant enters only the proposal.
The acceptance test includes the new ABCMB spectrum, full Planck
score with original lowE bins, all priors and coordinate
Jacobians. The other 18 foreground parameters have a conditional
multiple-try update with 512 candidates, reusing the selected
spectrum. The coordinate frame is fitted for 64 rounds and frozen.
We drop the first 96 rounds and keep 288 per chain.

The Metropolis correction targets the selected *numerical* ABCMB
model. It can correct a reversible proposal driven by an approximate
force. It cannot remove differences between two Boltzmann
discretizations. These runs use zero fresh physical Jacobians per
proposal. A live-gradient measurement must account separately for
the physical derivatives.

## Matched T4 runs

Each job used a separate Tesla T4, JAX 0.8.1 and seed 728391. The
same bank, response, foreground update and sample counts are
required by the [comparison script](optics_chains.py). The full
angle control is the [earlier fitted run](PLANCK-CHAINS.md).
The other two use the same 120-column high-wave projection, small
angle correlations and sparse lens potential. The last also
changes the physical KSets and the perturbation error weights.

| Numerical model | Warm s / round | Proposals / s | Active s | Forward wall s | Min bulk ESS / wall s |
|---|---:|---:|---:|---:|---:|
| Full angle, 200 | 1.598 | 20.02 | 613.47 | 1,054.26 | 5.40 |
| Banded, 200 | 1.198 | 26.72 | 458.07 | 886.45 | 6.72 |
| Banded, weighted 164 | 1.061 | 30.17 | 411.55 | 852.73 | 6.95 |

The warm statistic is the median over all eight-round blocks after
the first. The 164-mode run gives 1.507 times the warm rate and
1.286 times the minimum bulk ESS per forward wall second of the
full-angle control. On the same 1,152 saved inputs, the device
replay time per 16 positions fell from 646.35 to 343.27 ms across
allocations. The remaining difference from conditional DISCO-CMB
is a factor of 2.18 at this device boundary. It would be incorrect
to apply this ratio to Markov transitions or effective samples.

The new run took 441.08 s through its first block, including
142.27 s of host setup and 77.96 s of scan compilation. CPU
production consumed 343.23 s across 768 groups. The visible
callbacks including waits consumed 29.21 s. At least 314.01 s of
production therefore overlapped other work. The earlier corresponding
times were 346.06 and 15.40 s. Fixed overhead and a larger share of
visible CPU waits reduce the end-to-end benefit of faster GPU work.
The sampled peak was 4,871 MiB for all three jobs. The measured JAX
allocator peaks were 4.05, 3.35 and 3.23 GB respectively.

The reverse check brought the new job to 860.24 s. Installation,
transfers and independent CPU checks are excluded. The one-time
response bank and selected CUDA images cost 421.17 and 176.22 s in
their original jobs. Adding those sequentially gives a first-use
budget of 1,450.12 s through the last forward block. This sum combines
separate measurements. It is not a single cold-start stopwatch result.

## Parameter estimates

There are 9,216 retained draws. The table shows posterior means,
marginal standard deviations and Monte Carlo standard errors of the
means. The last column divides ABCMB minus original-precision CLASS
by the quadrature sum of the two independent Monte Carlo errors.

| Coordinate | Mean | SD | MCSE | Bulk ESS | Tail ESS | Difference / MCSE |
|---|---:|---:|---:|---:|---:|---:|
| $\omega_b$ | 0.0223440 | 0.0001524 | 0.00000188 | 6,604 | 6,671 | -0.27 |
| $\omega_c$ | 0.120176 | 0.001370 | 0.0000163 | 7,038 | 7,289 | +2.15 |
| $h$ | 0.672643 | 0.006095 | 0.0000727 | 7,039 | 7,080 | -2.54 |
| $\tau$ | 0.054632 | 0.007619 | 0.0000984 | 5,924 | 4,761 | +1.22 |
| $\ln(10^{10} A_s)$ | 3.044916 | 0.015725 | 0.000203 | 6,004 | 4,780 | +1.45 |
| $n_s$ | 0.963750 | 0.004377 | 0.0000554 | 6,252 | 6,408 | -3.06 |

The maximum rank-normalized $\hat R$ across 27 parameters is
1.00313 or less. The sampler accepted 9,918 of 12,288 physical
proposals and 12,077 conditional foreground moves. Forty-seven
conditional batches had no valid candidate. The lowE table affected
2,829 physical decisions when replayed against the same uniforms.
Across 256 reverse paths the largest position residual was
$8.89\times10^{-16}$ or less, with zero lowE mismatches. A separate
process reproduced 3,152 input scores to within $6.4\times10^{-12}$
per component. Replaying the frozen response on 1,536 positions
gave a maximum active-force difference below $3.2\times10^{-13}$.
That check establishes consistency with the frozen proposal only.

## The residual against CLASS

The largest absolute six-parameter change from the same-seed
full-angle ABCMB run is 0.01452 posterior standard deviations in
$\omega_c$ (paired chain SE 0.00629). The more important independent
difference is in the tilt. ABCMB lies 0.0747 standard deviations
below the original CLASS posterior, or 3.06 combined MCSE. The
comparison therefore does not establish agreement within Monte
Carlo uncertainty for every parameter.

On a separate common set of 1,152 saved positions, reweighting from
weighted164 to the original CLASS scores predicts a tilt increase
of $0.08553\pm0.00890$ posterior SD. Changing CLASS resolution
alone gives $-0.08588\pm0.00796$. Reweighting to tighter CLASS
instead gives $-0.00035\pm0.00169$ directly from weighted164.
These three estimates share the inputs and are strongly correlated.
The result points to reference resolution as a large contributor.
It is a paired estimate, with no independent tight-CLASS Markov
chain in this comparison. The reported posterior still uses the
ABCMB numerical model.


## Reproduction files

The following links refer to the owner's private research archive.
Access to the fork alone does not grant access to the files.

- [Four-page comparison](https://drive.google.com/file/d/1Bh-zA0eb_gfcHNRtMu-gYfvsCoulX_RI/view) and [corner plot](https://drive.google.com/file/d/1_vV4lAzJ9gXPp68Wf6OtMUZgn9ffoUpm/view)
- [Retained draws](https://drive.google.com/file/d/1zAQiowyfvbgVIMBWL6paVSOdM389kvJa/view) and [parameter summary](https://drive.google.com/file/d/1Vcqno_pEz9HpW9HfEKyZI1zuQBUCpAVU/view)
- [Offline audit](https://drive.google.com/file/d/1emdeknEA_556nZ-36bs1E9nNsZnuEZho/view) (11,393,346 bytes)
- Banded 200-mode raw run, parts [1](https://drive.google.com/file/d/15Cc5trS0ieSQ7v23sQuqEym5pDaosGUX/view) · [2](https://drive.google.com/file/d/1qGlFBgKXnbeo0nETp_igY3wqT8zWrooR/view) · [3](https://drive.google.com/file/d/1la7TZZgNGZAU343qBKew1w1PDsqFigYX/view) · [4](https://drive.google.com/file/d/1doyNT3iPygutZEMDN9F3tSlmsDfqC1in/view) · [5](https://drive.google.com/file/d/1o83hsNxNlhbDR7FmLOIf4r_g0lSm5ati/view)
- Weighted 164-mode raw run, parts [1](https://drive.google.com/file/d/1oc2cHxz4hZn-UFYKbA5NtqHZyaiQaphh/view) · [2](https://drive.google.com/file/d/1VHmw3jdbaNCljA_C8edHUgclzwT2DKA3/view) · [3](https://drive.google.com/file/d/1eOWCgDLr-dQHfosAqJMChqyB5Fytd1gs/view) · [4](https://drive.google.com/file/d/1eGDFeXK_WK1Z2sKeetKtgJb-yDWZBuxh/view) · [5](https://drive.google.com/file/d/1UuPINZZ1GsqZcUJDpUu98OU5u90HlwTV/view)

The compact audit includes all four paired experiment summaries,
the three ABCMB samples, the original CLASS sample and the frozen
resolution comparison. With Python 3.12, install the three packages
in its requirements file, then run `python replay.py` in the extracted
directory. This checks all file hashes, recomputes the timing and
chain tables and redraws the four pages. The generated corner CSV
matched the original byte for byte in the audit environment. The
archive SHA-256 digest is
`ffcbe855fe685349521837815a35788468d0dac2aa923c7d0c246798364bc6e9`.

The large raw archives contain positions, intermediate spectra,
run identifiers, posterior diagnostics and package locks. Extract
all five parts into one directory for each run. To repeat a full
calculation, use the corresponding commit in `run/commit.txt`,
the [run commands](RUN.md#compact-projection-profiles) and separately
installed Planck likelihood data.


## A direct check using the 200-mode chain

[Mean estimates](paired-means.json) · [Estimator](../reference/paired_means.py) ·
[CLASS replay](../reference/paired_optics.py) · [Foreground checks](paired-foregrounds.json)

This calculation uses the 200-mode banded trajectory. It addresses
a different question from the common-input weighted164 comparison.
For each of the 32 chains take the first retained row from every
eight-round block. Run CLASS 3.4.4.0 at the original resolution on
all 1,152 distinct physical inputs. Reevaluate each spectrum using
Cobaya 3.6.2 and clipy 0.16 with the recorded nuisance parameters.
This required 6,215 s on three CPU processes and 18,321 summed worker
seconds. Rescoring the supplied ABCMB spectra separately changed no
component by more than $5.7\times10^{-12}$ after aligning the constant
prior offset.

The mean and standard deviation of CLASS minus ABCMB log likelihood
were +0.22464 and 0.27639. The standard deviations for Plik, Commander
and SimAll were 0.27519, 0.00537 and 0.00385 respectively. SimAll
values differed in 762 rows. The Kish fraction was 0.9270. This
measures weight concentration and does not correct for autocorrelation.

For any reported quantity $g$, let $S$ denote the ABCMB chain, $P$
its paired subset and $w_i=\exp(\log L_{C,i}-\log L_{S,i})$. Estimate
the CLASS mean by

$$
  \widehat\mu_C=\bar g_{S}+
  \left[\frac{\sum_{i\in P} w_i g_{C,i}}{\sum_{i\in P} w_i}
        -\bar g_{S,P}\right].
$$

For raw parameters $g_{C,i}=g_{S,i}$. The first term uses 9,216
retained draws. The change in brackets uses 1,152. Delete one
whole chain from both terms together for each jackknife replicate.
The covariance between terms contributes to the predicted error.
Add the independent CLASS chain's squared MCSE to its variance.
The first three numeric columns below use the ABCMB posterior SD.
The residual subtracts the independent CLASS mean.

| Parameter | Raw difference | Predicted change ± SE | Residual | Residual / combined MCSE |
|---|---:|---:|---:|---:|
| $\omega_b$ | +0.00690 | +0.01611 ± 0.00967 | +0.02301 | +0.96 |
| $\omega_c$ | +0.04122 | −0.03655 ± 0.00815 | +0.00468 | +0.18 |
| $h$ | −0.04721 | +0.05180 ± 0.00855 | +0.00459 | +0.18 |
| $\tau$ | +0.03076 | −0.01710 ± 0.00569 | +0.01366 | +0.52 |
| $\ln(10^{10}A_s)$ | +0.03492 | −0.00979 ± 0.00542 | +0.02513 | +1.00 |
| $n_s$ | −0.07182 | +0.08632 ± 0.00691 | +0.01450 | +0.55 |

The change of numerical theory explains much of the shift in tilt
and Hubble parameter. These are diagnostics of the mean only. All
ABCMB posterior files still contain the original draws.

### The largest foreground residual

The largest residual for the raw estimator was −3.09 combined MCSE
for the 143 GHz Poisson amplitude (−0.0575 posterior SD). After
inspecting this contrast we also evaluated the existing [foreground
mean estimators](FOREGROUND-MEANS.md). This is a post hoc diagnostic.
All three estimates and all 16 eligible amplitudes are retained.

For the analytic and candidate-pool estimates, use the analytic
conditional mean at **each** solver's sky for the paired change.
The first and independent reference terms use the estimator named
in the row. Each reference error below uses 32-round nonoverlapping
batch means. The raw analysis above uses the reference's ordinary
MCSE. The results for the 143 GHz amplitude are as follows.

| Estimator | ABCMB | Predicted change | Prediction | Independent CLASS | Residual / MCSE |
|---|---:|---:|---:|---:|---:|
| Raw | 47.1937 | −0.1685 | 47.0252 | 47.4733 | −3.09 |
| Analytic conditional | 47.2574 | −0.1448 | 47.1126 | 47.3796 | −2.16 |
| Candidate pool | 47.2358 | −0.1448 | 47.0910 | 47.2337 | −1.80 |

With 16 or 64 rounds per batch the corresponding residuals are
−3.08 or −3.10, −2.13 or −2.15, and −1.81 or −1.82. The result
depends on the mean estimator. The raw discrepancy remains an open
check, and no estimator replaces the original samples.

### Files for the paired checks

[Part 1](https://drive.google.com/file/d/1VNYCxERefvad1XqCUKOss63-zKSWWtxT/view) · [Part 2](https://drive.google.com/file/d/1oFIXiNU-PWh-Z28eLC86OzZrXfW8iptX/view) · [Part 3](https://drive.google.com/file/d/1toM5itW3eVz9uhnUw1VKm8ptnhVCH-Zv/view) · [Foreground moments](https://drive.google.com/file/d/1gIrVSePPi1Id1Yjknuw7eRZZ5BmXswzj/view)

Extract the three CLASS parts into one directory and the foreground
archive into another. Verify both manifests. With the HMC directory
on PYTHONPATH, run the following without a GPU.

~~~bash
cd "$PAIRS"
sha256sum -c MANIFEST.sha256
python -m reference.paired_means class-base analysis recovered.json
cmp paired-means.json recovered.json
cd "$MOMENTS"
sha256sum -c MANIFEST.sha256
python -m reference.paired_foregrounds . recovered.json
cmp paired-foregrounds.json recovered.json
~~~

Both comparisons reproduced the archived JSON byte for byte.
[paired_conditional.py](paired_conditional.py) builds the 16 paired
statistics from the two sets of saved skies with the original
likelihood data. Its inputs are the 200-mode stream directory, the
extracted class-base directory, the baseline data directory and the
destination NPZ path, in that order.
