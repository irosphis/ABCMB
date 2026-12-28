# Independent Cobaya and CLASS posterior control

[CLASS diagnostics](metropolis.json) · [ABCMB diagnostics](mixed-t4.json) ·
[Differences](metropolis-minus-abcmb.json) · [Matched replays](REPLAY.md)


The six cosmological means agree within one estimated combined
Monte Carlo standard error in this comparison. The CLASS Metropolis
chains are still poorly mixed. Their largest rank-normalized split
R-hat is 1.027, the smallest cosmological bulk ESS is 135 and the
first-lag autocorrelations exceed 0.99. These draws leave a meaningful
uncertainty on small shifts. In particular, agreement to this precision
does not rule out the spectral tilt shift observed in the paired replay.

## Data and methods

This comparison uses Planck 2018 Plik TTTEEE, Commander TT and original
SimAll EE. It includes lensing of the spectra and excludes reconstruction.
All six cosmological and 21 foreground or calibration parameters vary.
Both analyses use the same priors, including uniform h, one Planck
calibration prior and one joint SZ term. See the physical settings in
[the reference description](https://github.com/irosphis/ABCMB/blob/290b28d9c8a9fc69ccaa952db22fdeec5d8828c0/research/planck/hmc/reference/README.md).
The codes use HyRex and HyRec and differ in numerical integration and
thermal history. Both interfaces use clipy. Agreement of their scores
alone does not independently validate the full Planck C implementation.

* The four original CUDA chains use direct ABCMB scores for fixed-length
  BlackJAX proposals with the frozen expansion and a conditional foreground
  transition. They contain 12,288 post-warmup states. Their minimum
  cosmological bulk and tail ESS are 5,373 and 5,876.
* Four Cobaya 3.6.2 processes use CLASS 3.4.4.0 with separate seeds
  718205 through 718208. Cosmology and foreground blocks have factors
  1 and 2. Proposal learning is off. A fixed covariance from the ABCMB
  pilot sets proposal widths only. CLASS supplies each new slow spectrum.
  The retained records preserve repetitions when a proposal is rejected.
* Each Cobaya process wrote 4,200 rows. Integer weights expand to
  14,145, 13,777, 13,997 and 14,141 states. The same 13,777-state prefix
  in each chain is trimmed by 3,444 states at the start. Rounding the
  remaining length down to a multiple of four leaves 10,332 per chain.
  Acceptance ranges from 29.69% to 30.49%. Across all 27 parameters
  the minimum bulk ESS is 122 and minimum tail ESS is 177.
* The local shell collecting the four chains returned exit 1 without
  an error message. All four processes wrote their completion records
  after Cobaya returned. Each final row count, integer weight sum and
  acceptance rate was checked. The logs contained no errors or tracebacks.
  The independent analysis completed successfully. The wrapper exit
  remains unexplained and is recorded for reproducibility.

## Parameter estimates

The central intervals span the 16th and 84th percentiles. The last
column is the CLASS minus ABCMB mean divided by the quadrature sum
of their estimated Monte Carlo standard errors. Posterior variation
and uncertainty on a chain mean are different quantities.

| Parameter | CLASS mean | CLASS SD | CLASS interval | ABCMB mean | Difference in MCSE |
|---|---:|---:|---:|---:|---:|
| omega_b | 0.0223446 | 0.0001426 | 0.0222007 to 0.0224916 | 0.0223473 | -0.254 |
| omega_c | 0.120153 | 0.001428 | 0.118700 to 0.121663 | 0.120095 | +0.491 |
| h | 0.672828 | 0.006218 | 0.666239 to 0.679466 | 0.673094 | -0.525 |
| tau | 0.054338 | 0.007334 | 0.047351 to 0.061251 | 0.054521 | -0.353 |
| ln(10^10 A_s) | 3.04436 | 0.01578 | 3.02909 to 3.05872 | 3.04423 | +0.106 |
| n_s | 0.964358 | 0.004483 | 0.959913 to 0.968987 | 0.964013 | +0.884 |

The largest shift over all 27 means is 2.13 combined MCSE in
gal545_A_217. The largest absolute change in a cosmological correlation
is 0.105, and the largest standardized change across correlations is
2.14. These are maxima over multiple comparisons.

## Resource use

The CPU platform exposed AMD EPYC 9V74 processors with a four-core
quota and a 16 GiB memory limit. The four processes ran concurrently
with other research compilations. The longest process used 30,871
seconds of wall time and the four workers made 6,619 CLASS evaluations.
The T4 ABCMB session used 6,167 seconds plus a reusable 260-second pilot.
The hardware, sample counts, scheduling, numerical methods and transition
kernels differ. Their wall-time ratio does not isolate a solver speedup.
