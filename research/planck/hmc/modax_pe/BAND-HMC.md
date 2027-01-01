# Eight live-gradient chains on the Planck 2018 likelihood

[Corner plot](https://drive.google.com/file/d/1dbkoCFazcJ_O06wS6R07ONbBDpmGX2UZ/view) · [CLASS overlay](https://drive.google.com/file/d/1W2DShVx_8N_lM1nQU5KPrnSWxGCc5kZm/view) · [27-parameter samples](https://drive.google.com/file/d/1Ffm0D8WdJ1BXwqM-qqUyN2LDUYxl38x1/view) · [Run record](band-hmc-t4.json) · [Analysis](band_hmc_report.py) · [Launch](RUN.md)

## What changed

This run uses the [164-mode weighted response](BAND-FORCE.md) at
every physical drift. The [earlier control](DIRECT.md) used 200 modes
and FP64 perturbations. The new result combines a smaller grid, a
source-weighted error controller, mixed precision and a compressed
optical integration. The changes affect the numerical likelihood.
The main result is a measurement of the complete inference procedure
with this set of changes.

The sky comes from ABCMB, HyRex, modax 0.9.0 and Enzyme. Each group of
eight solves four dynamical sensitivity directions and adds the two
primordial derivatives during projection. Lensing of the primary spectra
is included. The likelihood comprises full Plik TTTEEE, Commander TT and
the original SimAll EE lookup. There is no reconstruction likelihood.
Both runs use the same flat LCDM inputs and uniform prior on $h$.
The 21 shared calibration and foreground parameters enter the joint fit.

## One round

In each of the eight chains, draw a momentum and perform three BlackJAX
velocity Verlet drifts of size 0.40 in 27 transformed coordinates.
The initial force is available from the preceding state. There are
$8\times3=24$ fresh physical sky and derivative evaluations per round
and 12,288 across the forward trajectories. Each group runs in
parallel. The time sequence of drifts is sequential.

The kick uses a one-bin secant for lowE. For a deterministic position
force $F(q)$, a kick $p\mapsto p+\epsilon F(q)$ and a drift
$q\mapsto q+\epsilon M^{-1}p$ are unit-Jacobian shears wherever
differentiable and preserve volume by translation even for a table
jump. The symmetric composition with momentum reversal is an
involution in exact arithmetic. Its acceptance probability is

$$
 \min\{1,\exp[\log\pi(q')-\log\pi(q)+K(p)-K(p')]\}.
$$

Here $\log\pi$ uses the original lowE table and the prior with the
coordinate Jacobian. Removing just the table from the saved
acceptance comparisons would change 911 of 4,096 decisions. Including
it gained 760 acceptances and lost 151. The separate foreground kernel
checks up to 512 candidates using the current physical sky and
reuses the spectral columns to refresh the force. That kernel accepted
3,609 updates. See the [conditional transition](MULTIPLE-TRY.md) for
the distinction from a full multiple-try step.

## Timing and diagnostics

Both jobs used one Tesla T4, JAX 0.8.1, BlackJAX 1.3, seed 821379,
the same pilot positions and the same trajectory schedule. Each
initialized the preconditioner using its own local spectral derivatives.
Their matrix digests differ. Both discarded the first 128 of 512
rounds and kept 3,072 draws including repetitions.

| Measurement | Earlier FP64 | Live 164 |
|---|---:|---:|
| Warm joint force, eight positions, s | 8.4675 | 2.1035 |
| Median round, s | 25.6424 | 6.6912 |
| Total time in sampling blocks, s | 13,122.04 | 3,430.52 |
| Program start through first eight rounds, s | 1,421.40 | 793.60 |
| Program start through sampling, s | 14,349.66 | 4,178.97 |
| Including reverse replay, s | 14,555.82 | 4,232.04 |
| Sampled peak board memory, MiB | 10,149 | 7,163 |
| Accepted HMC proposals | 3,769 | 3,782 |
| Largest absolute log acceptance ratio | 0.967 | 0.931 |
| Maximum rank split R-hat, 27 parameters | 1.00676 | 1.00611 |
| Minimum bulk ESS | 966 | 1,014 |
| Minimum tail ESS | 514 | 1,472 |
| Minimum bulk ESS per second through sampling | 0.0673 | 0.2426 |

The time ratio for the sampling blocks was 3.83. The measured
program-time ratio was 3.43. The FP64 job built its CUDA
images during the run. The mixed job loaded a private cache in a
separate 3.28 s prebuild, excluded from its sampling clock. A separate
cold build of the three identical SM75 images took 306.33 s. Charging
that time to the mixed job gives a **3.20** estimated ratio. This
estimate combines separate sessions. Both clocks exclude Colab
allocation, package provisioning, input transfer, generation of the
shared pilot positions and independent CPU analysis. The measured
memory figure is board telemetry. GPU timing uses synchronized results.

All 64 reverse trajectories returned to the same lowE contribution.
The largest errors in position, momentum and log ratio were
$4.08\times10^{-8}$, $2.43\times10^{-6}$ and $7.38\times10^{-5}$,
rounded up. No forward trajectory had an absolute log ratio above 1,000.
A finite reverse test cannot exclude errors near other lookup boundaries.

## Six cosmological marginals

Each interval spans the empirical 16th to 84th percentiles. The
last column divides the difference from the independent four-chain
Cobaya and CLASS run by the pooled standard error of the means.

| Parameter | Mean ± SD | Central 68% | Bulk ESS | Tail ESS | Difference in MCSE |
|---|---:|---:|---:|---:|---:|
| $\omega_b$ | 0.0223440 ± 0.0001536 | [0.0221884, 0.0224977] | 1,131 | 1,797 | -0.16 |
| $\omega_c$ | 0.120165 ± 0.001405 | [0.118764, 0.121546] | 1,014 | 1,597 | +1.11 |
| $H_0$ | 67.268 ± 0.624 | [66.645, 67.886] | 1,025 | 1,659 | -1.42 |
| $\tau$ | 0.05402 ± 0.00781 | [0.04649, 0.06181] | 1,634 | 1,710 | -1.53 |
| $\ln(10^{10} A_s)$ | 3.04354 ± 0.01601 | [3.02814, 3.05963] | 1,643 | 1,690 | -1.63 |
| $n_s$ | 0.96384 ± 0.00440 | [0.95941, 0.96825] | 1,085 | 1,749 | -1.47 |

The largest absolute difference in a cosmological correlation was
0.0266 (rounded up). Across 27 means the largest standardized
difference was +2.46 for the 100 GHz Galactic dust amplitude
`gal545_A_100`, about 0.058 posterior standard deviations.
The two theory implementations use different recombination codes
and numerical settings. Their likelihood interface uses the same
clipy implementation. Independent theory and identical-spectrum
checks answer different questions.

A separate Cobaya process rescored 2,088 spectra with their original
positions. The maximum component discrepancies were
$6.14\times10^{-12}$ for Plik, $8.53\times10^{-14}$ for both low
multipole likelihoods and $9.33\times10^{-15}$ for the prior after
allowing a constant. The comparison uses the same clipy version in
both processes.

## Reproduction

Start from the [verified input positions and environment](RUN.md).
The live option requires the positions file only. Use a fresh work
directory and a T4 for the hardware comparison.

~~~bash
bash research/planck/hmc/modax_pe/planck2018.sh live164 "$INPUTS" "$WORK" --install
~~~

The driver retains the full numeric checkpoints. The [fixed-position
gradient study](BAND-FORCE.md) covers the same response, including
finite differences and the separate conditional DISCO-CMB stage timings.
The [split sampler](BANDED-CHAINS.md) uses a different proposal and cost
per trajectory. The device-only DISCO timing is not a sampler benchmark.


### Reproduction archive

The [sampling checkout](https://github.com/irosphis/ABCMB/tree/68922dc9f88962326e33c759f5602bd85d3f55ff/research/planck/hmc)
and the [analysis program](band_hmc_report.py) have different revisions.
The six private Drive parts include all live checkpoints, the independent
control summaries and draws, the required subset of the earlier FP64
run, telemetry and the package lock. Extract them into one directory.
All 250 entries passed `sha256sum -c MANIFEST.sha256`. Rebuilding the
comparison in the extracted directory reproduced the JSON byte for byte.
Use the repository environment with `research/planck/hmc` on the module
path.

~~~bash
python -m modax_pe.band_hmc_report previous . reproduced.json
cmp results/band-hmc-t4.json reproduced.json
~~~

| Archive | MB | SHA-256 |
|---|---:|---|
| [Part 1](https://drive.google.com/file/d/1aGRYMIe5AKuqrD5PifudJ8JthShJFy4T/view) | 89.83 | `32ab9bc9e982df8dc1aa8d1f8ec4341b590bff4b7ce4e6c079423984f033de8b` |
| [Part 2](https://drive.google.com/file/d/1ZWv-HmMGqUbV4qsjTtV4KWBPnwfgRxQq/view) | 90.43 | `ce67471382561fa6640eacff53a2b330c673c252b1301c00020d367cae1dc333` |
| [Part 3](https://drive.google.com/file/d/1ZlmPx2k4VP6bt2BEcbYxdBLLkmG1Bmj8/view) | 90.43 | `60ff9d3e5b918f142ab73e72534e391b36437a8bf42f6312214798eb7d9b0a9a` |
| [Part 4](https://drive.google.com/file/d/1gXnWRxv6xAPyqqVA5J5etyUW4Khc2w8V/view) | 91.21 | `7851d70c573ea2489cdc6fad0a9421385c8e4f7f3fa3ce65efe3668f6d700bb3` |
| [Part 5](https://drive.google.com/file/d/1eLXOUNhidCaIHcVfS90gPQ3mFTHsgwQK/view) | 90.91 | `89aa1764bdcb688d5248813d8ff9352f28913876116d15a0f9b1797916b6cf7c` |
| [Part 6](https://drive.google.com/file/d/1if5KcS8vvIS_930VPGPTrFbrNi3TBAyM/view) | 14.76 | `78877723db54fa00f541d9937548cdc115d565dfd662854aeb5fc40d139fa940` |
