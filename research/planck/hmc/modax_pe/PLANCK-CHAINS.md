# Planck 2018 with 32 direct ABCMB chains

[New 164-mode run](BANDED-CHAINS.md) · [Results PDF](https://drive.google.com/file/d/1XvyA50WXN96nLqmE7mGn9YiNuc9_SkbL/view) · [Chains and offline analysis](https://drive.google.com/file/d/15rL0O8h54MSBslbTdnXaKJdJqzZphGDo/view) ·
[Run commands](RUN.md) · [Earlier matched runs](BATCHED-CHAINS.md) ·
[Frozen proposal coordinates](ACTIVE-FRAME.md) · [CPU and GPU limits](BOTTLENECKS.md) ·
[Device stages](../projection/ANGULAR-RESIDUAL.md) · [Independent theory](../reference/README.md)

## What changes in the calculation?

Each run uses 32 chains, 384 rounds and the same 96-round discard.
A round includes 32 new physical ABCMB endpoints, an accept or reject
decision for each, and 32 conditional foreground transitions. The
32 positions cost 6,400 independent wave trajectories. The T4 evaluates
two groups of 16. A serialized CPU queue prepares the next group
while the device processes the current group. Within each chain
the order of accepted states remains sequential.

The six cosmological parameters and three calibration parameters
move together. Each fixed-length split HMC step uses an affine force
constructed from [16 stored physical responses](PILOT-RESPONSE.md).
There is no fresh derivative solve inside these runs. The score at
the endpoint uses a new perturbation solve, lensed spectra, full
Plik TTTEEE, Commander TT, the original tabulated SimAll EE, priors
and transformation Jacobians. Lensing reconstruction is off. The
[conditional foreground kernel](MULTIPLE-TRY.md) draws 512 candidates
and updates the remaining 18 parameters using the accepted sky.
For the cost of fresh gradients see the [live derivative run](MULTIPLE-TRY.md#live-four-direction-force-16-chains).

The five numerical schedules use the same seed 728391, starting points,
pilot, angular step, 27 parameters and foreground procedure.

* `primary` uses a moving FP64 endpoint with quintic interpolation.
* `offset` uses three single-precision evolution phases (SSS), the
  common radial grid and a [batched lensing transform](BATCHED-CHAINS.md).
* `opacity` also switches to [opacity cell integrals](THERMAL-VALUES.md).
* `combined` adds the [two-worker thermal batch](THERMAL-SAVES.md),
  [pivoted local solves](THERMAL-LU.md), FP32 source products and
  [time projection](../projection/TIME-PANELS.md). A fixed basis
  collects the smooth parts of 499 time samples into 224 columns over
  2,112 of 2,496 transfer wave numbers. The original time samples
  remain available to construct the moments. The other waves keep
  the full time integral. The primary matrix, geometry, selected
  reductions and final likelihood use FP64.
* `frame` keeps the `combined` numerical target. It estimates the mean
  and Cholesky factor of the nine active coordinates once from rounds
  1–64, freezes both and discards a further 32 rounds. The sampler
  still evaluates the full angle range. The newer angular window is
  a [separate fixed-input experiment](../projection/ANGULAR-RESIDUAL.md).

## Measured execution costs

The T4 ran each configuration separately. The warm median excludes
the first block. Proposals count rejections. Wall time starts at the
sampler and ends at the last forward block, including compilation.
First use adds the separately measured 421.17 s derivative bank and,
for the last two rows, 176.22 s of [offline kernel building](PREBUILD.md).
The pricing assumes a new bank and zero reusable compiled images. It
excludes package installation, data staging, CPU audits and archive
transfer. Colab billing also includes allocation overhead and separate audits
performed on the instance.

| Run | s per round | Proposals/s | Wall s | First use s | Sampled peak MiB | Allocator peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `primary` | 5.817 | 5.50 | 2,716.7 | 3,137.8 | 5,083 | 2,812 |
| `offset` | 1.948 | 16.43 | 1,331.2 | 1,752.4 | 8,967 | 5,926 |
| `opacity` | 1.853 | 17.27 | 1,273.3 | 1,694.4 | 8,967 | 5,925 |
| `combined` | 1.637 | 19.54 | 1,049.5 | 1,646.9 | 4,871 | 3,826 |
| `frame` | 1.598 | 20.02 | 1,054.3 | 1,651.7 | 4,871 | 3,860 |

The allocator tracks JAX-managed bytes. The board trace includes
other allocations. A sampled peak can miss short spikes. The high
wave time table shrank from 1,558,987,776 to 977,873,664 bytes.
The rest of the change in board peak also reflects temporaries
and their lifetimes. Allocation and clocks varied across sessions.

| Run | Busy fraction | SM MHz | Retained samples of telemetry | Scan compiler s | Visible CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `offset` | 87.7% | 1,362 | 2,114 | 76.48 | 69.1 |
| `opacity` | 89.5% | 1,413 | 2,019 | 76.13 | 54.8 |
| `combined` | 94.7% | 1,340 | 1,782 | 72.08 | 16.1 |
| `frame` | 94.3% | 1,399 | 1,756 | 77.90 | 15.4 |

Busy time is the average nvidia-smi fraction with a GPU kernel
active in retained block intervals. This measure cannot estimate the
fraction of peak arithmetic throughput. The visible callbacks cover
all sampling blocks. Most [thermal work overlaps the GPU](BOTTLENECKS.md).

## Useful samples and numerical checks

Each of the five runs retains 9,216 draws. Take the worst rank-normalized
split R-hat and the minimum of each ESS over all 27 parameters. ESS/s
includes all first-use expenses. The last column is the first multiple
of eight after which every measured prefix passed the mixing cuts
(R-hat at most 1.01, bulk and tail ESS at least 400, fixed discard).
It is a retrospective diagnostic. All estimates use the full run.

| Run | Max R-hat | Bulk ESS | Tail ESS | Bulk ESS/s | Tail ESS/s | Sustained round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `primary` | 1.00789 | 3,385 | 3,397 | 1.079 | 1.082 | 336 |
| `offset` | 1.00819 | 3,271 | 2,870 | 1.867 | 1.638 | 376 |
| `opacity` | 1.00818 | 3,326 | 3,135 | 1.963 | 1.850 | 376 |
| `combined` | 1.00874 | 3,306 | 2,837 | 2.007 | 1.723 | 376 |
| `frame` | 1.00341 | 5,696 | 4,481 | 3.449 | 2.713 | 208 |

Changing the timing and quadrature alone made the retained tail worse
from `opacity` to `combined`. With the numerical options fixed, the
[one-time proposal change](ACTIVE-FRAME.md) raised the joint minimum
bulk and tail rates by 72% and 57% respectively. The sampler ran 4.8 s
longer. The first sustained diagnostic crossing moved from 1,036.2 s
to 770.5 s on the sampler clock. Each trial uses one population.
Numerical paths already differ during warmup. A comparison of these
two allocations cannot identify the small difference in kernel speed.

Each decision column covers 12,288 attempts including warmup. The
lowE column counts changed main decisions after removing only SimAll
from the Metropolis ratio at fixed proposals and random uniforms.
A separate CPU Cobaya process rescored the same stored spectra.
The two paths share clipy. This comparison checks the adapter.

| Run | Main accepted | Foreground accepted | Changed without lowE | Rescored rows | Largest component error |
| --- | ---: | ---: | ---: | ---: | ---: |
| `primary` | 9,535 | 12,089 | 3,077 | 3,152 | 5.91e-12 |
| `offset` | 9,485 | 12,070 | 3,068 | 3,152 | 5.91e-12 |
| `opacity` | 9,504 | 12,074 | 3,106 | 3,152 | 6.82e-12 |
| `combined` | 9,494 | 12,068 | 3,086 | 3,152 | 6.14e-12 |
| `frame` | 9,913 | 12,074 | 2,726 | 3,152 | 5.68e-12 |

The reverse audits check a final block of trajectories in finite
precision. The largest log ratio discrepancy with the frozen metric
was 3.15e-7. No reverse path changed a tabulated lowE score.

| Run | Paths | Max position residual | Max momentum residual | Max log ratio residual | lowE mismatches |
| --- | ---: | ---: | ---: | ---: | ---: |
| `primary` | 256 | 4.44e-16 | 8.44e-07 | 1.24e-06 | 0 |
| `offset` | 256 | 4.44e-16 | 5.01e-06 | 2.98e-05 | 0 |
| `opacity` | 256 | 4.44e-16 | 3.25e-12 | 1.45e-10 | 0 |
| `combined` | 256 | 4.44e-16 | 4.40e-12 | 1.50e-10 | 0 |
| `frame` | 256 | 8.88e-16 | 9.15e-09 | 3.15e-07 | 0 |

## Constraints from the fitted metric

These numbers apply to the mixed-precision alternate quadrature.
The [CLASS control](../reference/CLASS-HMC.md) has four independent
chains with 1,536 retained positions each, different innovations and
the same priors. Both likelihoods include the full Plik foreground
model and a common calibration. See the [physical conventions](../reference/README.md)
for radiation, helium, recombination, lensing and reference precision.
The last column is ABCMB minus CLASS divided by the standard error
of the difference, adding their Monte Carlo variances. The quoted
marginal intervals are the 16th and 84th percentiles.

| Parameter | Mean | SD | 16th | 84th | CLASS mean | Difference in MCSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baryon density | 0.0223441 | 0.0001522 | 0.0221922 | 0.0224945 | 0.0223449 | -0.25 |
| Cold matter density | 0.120156 | 0.001364 | 0.118771 | 0.121497 | 0.120107 | +1.53 |
| H0 in km/s/Mpc | 67.273 | 0.609 | 66.663 | 67.892 | 67.301 | -1.96 |
| Optical depth | 0.05463 | 0.00765 | 0.04710 | 0.06204 | 0.05440 | +1.22 |
| Log amplitude | 3.04476 | 0.01580 | 3.02919 | 3.06039 | 3.04437 | +1.04 |
| Scalar index | 0.96381 | 0.00439 | 0.95936 | 0.96817 | 0.96408 | -2.47 |

The maximum change in a cosmological correlation coefficient is
0.0143. Scalar tilt differs by −2.47 combined Monte Carlo standard
errors (−0.060 CLASS posterior SD). The largest standardized mean
change across the full model occurs for `ps_A_100_100`, −3.05 MCSE
(−0.058 CLASS posterior SD). The two metrics have the same target
on paper, but only a finite sample and a floating point implementation
are available. Do not pool the five runs or interpret the agreement of
the contours as an independent validation of physical accuracy.

[Block comparisons](mean_uncertainty.py) retain whole time blocks of
16, 32, 48 or 96 rounds. For each run use the covariance of non-overlapping
block means divided by the number of blocks. For matched trials apply
this to the paired difference. For the independent CLASS reference add
the two covariances. Simulating 65,536 draws from the corresponding
27-dimensional Gaussian correlation matrix gives a 95% threshold near
3.07 for the maximum absolute standardized difference in that comparison.
For the point source amplitude the values were −3.05, −3.12, −3.01
and −3.14. Two block choices cross the approximate threshold. The
result is sensitive to the variance estimate. All four comparisons
of `frame` to `combined` were inside their simultaneous bands. The
calculation conditions on the common setup and uses one population
per schedule. It does not bound systematic solver error.

## Two checks on the mean differences

The [conditional foreground calculation](FOREGROUND-MEANS.md)
reused all supported proposals without changing the saved draws. With
32-round blocks, the raw `ps_A_100_100` means were 259.779 ± 0.315 for
ABCMB and 261.402 ± 0.414 for CLASS. Pool averages gave 260.167 ± 0.165
and 260.606 ± 0.219 respectively. The fitted-run median ratio of raw
to pooled mean variance was 5.49 over the 18 foreground amplitudes.
These retrospective estimates give no new cosmological draws. All
constraints and contours above still use the original Markov states.

A separate [matched replay](../projection/ANGULAR-RESIDUAL.md)
uses the same 1,152 positions for each calculation. The source is
the 224-column, full-angle endpoint. The destination is tight CLASS.
Reweighting to the two calculations gives the following destination
minus source estimates in posterior standard deviations. The errors
use the influence series for the paired difference.

| Quantity | Shift | Monte Carlo SE |
| --- | ---: | ---: |
| h | −0.0102 | 0.0030 |
| Scalar index | −0.0118 | 0.0029 |
| Point source 100 | −0.0053 | 0.0026 |

These signs go the other way from CLASS minus ABCMB in the independent
chain comparison. Tight CLASS differs from the CLASS sampler settings.
This replay cannot explain the full discrepancy or exclude other
numerical effects. It gives a centered RMS score difference of 0.09094,
a maximum absolute difference of 0.342 and 1,012 changed lowE values.
The two normalized Kish fractions are 0.985 and 0.972. The largest
of the 27 absolute shifts was 0.0118 for scalar tilt. The change
from summing all times to using 224 columns alone gave a maximum
estimated shift of 0.000033 and no lowE changes. The dominant
disagreement with tight CLASS predates that compression.

## Results and reproducibility

The owner's private Drive contains the
[nine-page report](https://drive.google.com/file/d/1XvyA50WXN96nLqmE7mGn9YiNuc9_SkbL/view),
[ABCMB corner plot](https://drive.google.com/file/d/1L4u93CCXuQLuTUBPBKmC8IVnZRQKw7Nl/view),
[CLASS overlay](https://drive.google.com/file/d/1Sr38wgQUkjL3Df61Kp1TgSHDZnviysA4/view) and
[offline analysis archive](https://drive.google.com/file/d/15rL0O8h54MSBslbTdnXaKJdJqzZphGDo/view).
The corner plots summarize six cosmological parameters. The joint
diagnostic tables cover all 27 sampled parameters. The archive holds
25 saved experiments, the independent CLASS draws, the common pilot
and the analysis scripts. The archive SHA-256 is
`753497c8d8aca346ac0213277973873a8b1801df675dd8dbad3e14d388963235`.

A clean extraction verified the 622 manifest entries. Running the
archive README commands with Python 3.12.14, NumPy 2.2.6 and Matplotlib
3.11.2 reproduced the two aggregate JSON files and twelve CSV files
byte for byte. The figure scripts also regenerated the four report
PDFs. The two scripts below can run directly from the extracted root
in that environment. The remaining commands and a draw-loading example
are in the archive README.

~~~bash
sha256sum -c SHA256SUMS
python physical_summary.py . --output rebuilt
python execution_report.py . --output rebuilt
~~~

Use the [installation, data and launch guide](RUN.md) to rerun a
physical chain. [Combined and fitted code](https://github.com/irosphis/ABCMB/tree/0fea0fe8c8cc69d607629c4fdf1ce0483921243d)
and [opacity code](https://github.com/irosphis/ABCMB/tree/1e8f907bc50b00a7a9bd2fe9a590362499b30152)
identify the executed builds. The archive records each original
command, the pinned pilot and the data contract. Only the fitted
run uses `--warm-frame 64`. The later `--foreground-means` flag was
off in the measured runs. For full replay, extract all parts of a
given experiment into one empty directory and check its manifest.
Use a separate directory for each experiment.

**Fitted proposal coordinates**

[Part 1 of 5](https://drive.google.com/file/d/1bBtqQst-BS-H3VsrpY2vIrjZgnwAijs4/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1vfkUYZUoTJJb3X_luyMSRTzy0LwKVsti/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1rz0M-YHIiIl3obUcvdGcaEi5qjk_poIL/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1HnBvBdSVrtWycjdZ0vh5yKF7--xqxM7c/view) ·
[Part 5 of 5](https://drive.google.com/file/d/1d7_ayl6oLndcuzU2ScTJGPBL4sqxCH0s/view)

**Same numerical target with the original metric**

[Part 1 of 5](https://drive.google.com/file/d/1bfhbpVuHW7EVu0xj0oUYN2VQSH66Q6ps/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1Q1ocHCLJ73DqWsjegdTUveyycdha0t5k/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1_ecYyKq8ulmdmtKhksErqJVl5ZTkKHYp/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1nb2FLR2x2eugTJkk2gfTnSN8VdJZFYG6/view) ·
[Part 5 of 5](https://drive.google.com/file/d/1vz5RCchh7aC_9zpKJbSbqktxxXkDYxAS/view)

**Opacity change**

[Part 1 of 5](https://drive.google.com/file/d/1rDV_9KlWd7p_nIPyaNvckA2GiDxzpkuz/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1lfDFyki89YGUJIzHnGhkNUBHmLeMF609/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1iEAfKINtj3642KMkP2aLAJvjUwys0RPD/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1ywkt0u1XT0tJrka_UXcjcNHhzvLY8iiK/view) ·
[Part 5 of 5](https://drive.google.com/file/d/10fbjmqkMJqCia-Cy48MstBG2NsTmyGq0/view)

Earlier [batched angular](BATCHED-CHAINS.md) and
[moving FP64](PRIMARY-CHAINS.md) trials have separate records.
