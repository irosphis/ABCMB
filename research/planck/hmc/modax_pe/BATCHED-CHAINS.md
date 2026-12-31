# Batched CMB lensing in the 32-chain physical sampler

[Corner plot](https://drive.google.com/file/d/1zIBdrGln7RY6UUb95pMPL-C7qOC6Fyqd/view) ·
[Overlay with CLASS](https://drive.google.com/file/d/1NH_uQqgOETIS19y1a705a1fAdtskiz1F/view) ·
[Physical replay](PRIMARY-REPLAY.md) · [Moving quintic control](PRIMARY-CHAINS.md) ·
[Evaluated revision](https://github.com/irosphis/ABCMB/tree/d838bec182ad030abbeb18ebe42e5da0dbbeff2c)

The [follow-up runs](PLANCK-CHAINS.md) reuse this control and include
the CPU schedule, time projection and a fitted HMC metric. The figures
below refer to the first batched transform (`offset`).

## What executes in a round

The Tesla T4 runs 32 independent transitions, each with 27 parameters.
A fixed-length split HMC orbit updates nine whitened coordinates. A
multiple-try conditional kernel updates the 18 foreground amplitudes.
The first half of the population supplies 3,200 mode trajectories to a
physical endpoint and the second half supplies another 3,200. Each
cosmology has its own background, primordial power and Boltzmann state.

The [pilot derivative rule](PILOT-RESPONSE.md) with an affine correction
uses stored physical derivatives to propose motion. It does **zero new
ODE derivative solves** inside this run. The endpoint always solves the
Boltzmann equations anew. The true acceptance score for this numerical
target uses Plik TTTEEE, Commander TT, raw tabulated SimAll EE and the
shared priors. The optical-depth force may use a secant. The acceptance
test uses the original table. CMB spectra include lensing. The additional
lensing reconstruction likelihood is off. The [physical and prior
settings](../reference/README.md) include a uniform prior in h.

The new [optical path](../projection/moving_angles.py) confines the
history-dependent matter spline and potential integration to pairs.
The much smaller primary powers and lensing potential then flow to a
single batched transform for 16 skies. The CPU prepares the thermal
history of the next independent group while the GPU runs the current
one. The rescaled grid retains native long waves and falls back to the
moving integral when needed. No moving fallback occurred in this run.

## Three runs with the same starts and innovations

Each run used 384 rounds per chain with the first 96 discarded, leaving
9,216 draws. Keep these as three distinct numerical posteriors. They
share the seed 728391 and cannot be pooled as independent samples.
SSS denotes single precision inside each of the three ODE regimes.
The start and end states, some transforms and likelihood still use
double precision. The moving control uses FP64 integration and moving
radial functions.

| Quantity | Moving quintic | SSS cubic | SSS batched quintic |
|---|---:|---:|---:|
| Warm seconds per round, all chains | 5.817 | 2.188 | 1.948 |
| Proposals/s after warmup | 5.50 | 14.62 | 16.43 |
| Sampling wall through last state, s | 2,716.7 | 1,402.5 | 1,331.2 |
| Sum of synchronized production intervals, s | 2,235.3 | 845.0 | 748.6 |
| Exposed CPU callback time inside production, s | 27.3 | 53.0 | 69.1 |
| Board peak, MiB | 5,083 | 8,967 | 8,967 |
| Maximum rank-normalized split R-hat | 1.00789 | 1.00799 | 1.00819 |
| Minimum joint bulk ESS | 3,385 | 3,258 | 3,271 |
| Minimum joint tail ESS | 3,397 | 2,806 | 2,870 |
| Minimum bulk ESS/s including a fresh 421.17 s pilot | 1.079 | 1.786 | 1.867 |
| Minimum tail ESS/s with that pilot | 1.082 | 1.539 | 1.638 |

The warm round time fell 11.0% from SSS cubic. This comparison changes
both interpolation and lensing. For attribution, the [same-input
replay](PRIMARY-REPLAY.md) holds the offset recurrence, primary spline,
ODE history and Planck score fixed when changing the Wigner batch width.
Its projection and scoring time fell by 22.2% from the pairwise layout.
The end-to-end comparison also includes serial work and CPU waits.

The sampler clock includes setup and compilation. It excludes package
installation, archive transfer, the following reverse audit and the
separately prepared pilot. The outer scan compiler took 76.48 s.
The first prefix that kept passing the recorded diagnostic cuts through
the last block was round 376, at 1,315.2 s on this clock. The full
run used 0.47 Colab units by the observed balance change with a reused
pilot. The charge can vary between allocations.

The new layout used 650.66 s of CPU producer wall time. Only 69.10 s
were exposed inside callbacks, including 41.26 s waiting for queued
requests. This is 9.23% of production time. Most CPU work overlapped
the device and must not be added to device time. The sampled board
peak was 8,967 MiB. The JAX allocator high-water mark was 5,926 MiB.

## Physics and transition checks

The moving-to-batched change shifts the six cosmological means by the
following fractions of a moving-run standard deviation. Errors use the
standard error across 32 paired chain means. The common noise is
preserved, but decisions can differ between numerical targets.

| Parameter | Shift | Paired SE |
|---|---:|---:|
| Baryon density | −0.0096 | 0.0062 |
| Cold dark matter density | −0.0025 | 0.0077 |
| Hubble constant | −0.0042 | 0.0078 |
| Optical depth | +0.0037 | 0.0055 |
| Log amplitude | +0.0043 | 0.0052 |
| Scalar index | −0.0025 | 0.0078 |

The largest shift across all 27 coordinates was 0.0285 SD for the
SZ–CIB correlation amplitude. The moving control and batched run
differed on 762 main decisions and 187 foreground decisions out of
12,288. The change in H0 was −0.00262 ± 0.00483 km/s/Mpc. Compared
with SSS cubic it was −0.04503 ± 0.00476 km/s/Mpc. Resolving the
interpolation bias matters more here than the choice between these
two quintic evaluations.

| Parameter | Mean | Posterior SD | Difference from CLASS in pooled MCSE |
|---|---:|---:|---:|
| Baryon density | 0.0223481 | 0.0001548 | +0.824 |
| Cold dark matter density | 0.120120 | 0.001389 | +0.354 |
| H0 in km/s/Mpc | 67.291 | 0.621 | −0.601 |
| Optical depth | 0.05472 | 0.00765 | +1.729 |
| Log amplitude | 3.04483 | 0.01586 | +1.235 |
| Scalar index | 0.96388 | 0.00444 | −1.702 |

Of 12,288 proposals, 9,485 passed the main test. The foreground
acceptance was 98.23%. Removing lowE at fixed proposals and uniforms
would change 3,068 main decisions. The reverse check on 256 paths
had zero SimAll mismatches. The maximum position residual was
4.44e−16, the momentum residual 5.01e−6 and log-ratio residual
2.98e−5. These finite-precision discrepancies limit the numerical
reversibility claim. A separate Cobaya process covered 3,152 stored
inputs with a maximum absolute component difference of 5.92e−12.
Both likelihood adapters share clipy. The separate CLASS comparison
gave a maximum cosmological correlation change of 0.01892.

## Run

Use the pinned [installation and data instructions](RUN.md). After
setting the paths, a fresh work directory and the verified pilot files,
the following recovers the production options.

~~~bash
export XLA_CLIENT_MEM_FRACTION=0.90 XLA_PYTHON_CLIENT_PREALLOCATE=false
PIN=aadf6ef316867a30a7cecf290d3f948a532149aeee7217a349eed20d58f10470
python -m modax_pe.physical_run response "$WORK" --install \
  --positions "$POSITIONS" --data "$DATA" --pilot-bank pilot.npz --bank-sha256 "$PIN" \
  --chains 32 --blocks 48 --seed 728391 --linear-response --wide-endpoint \
  --pipeline-rounds apply --multiple-try --endpoint-sky ordered-offset-batch \
  --primary-spline quintic --common-grid --single-tables --phase-precision sss
~~~

## Private run files

The archives are in the owner's Drive. Extract all five into one
fresh directory and verify the manifest before reading the arrays.

[Part 1 of 5](https://drive.google.com/file/d/1gwIeRBGgu2MoE-r1cd6KdtNzHEQTsSqr/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1OONH2Evp8Xe3hmonIq6WCs9Jgdx-x20M/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1olt7rpAm-DjZP4knw77m8XMIHdsa1bfP/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1KCnOdKut6U8WuLglRyulaPq_YIZpG7iW/view) ·
[Part 5 of 5](https://drive.google.com/file/d/11EOlIdyyZ4zMql-XJ35HDNqVSeVlM0SN/view)
