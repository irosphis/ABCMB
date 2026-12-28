# Paired direct ABCMB endpoint replays on a Tesla T4

[Original CLASS comparison](REWEIGHT.md) · [Timing and shifts](replay-384.json) ·
[Baseline bands](native-bands.json) · [Optimized bands](optimized-bands.json)

The starting sample has 384 distinct retained positions from four chains
of the original direct ABCMB implementation. It covers rounds 528 through
2048 every 16 rounds. Each position has the same 27 physical coordinates
in all three re-evaluations. CLASS ran separately in Cobaya. All scores
use Plik TTTEEE, Commander TT and the original SimAll EE, with no
reconstruction likelihood. The optimized replay uses the cooperative
CUDA solver. The modax backend is a separate comparison.

## Device timing

The paired GPU process ran the original and optimized endpoints in that
order at every batch of four positions. Setup took 105.99 seconds.
After excluding the first two pairs, the remaining 94 batches gave
the following means in seconds per four positions.

| Method | Background | Evolution | Projection | Total with likelihood | Median total |
|---|---:|---:|---:|---:|---:|
| Direct Kvaerno5 | 0.4915 | 1.6582 | 1.6992 | 3.8633 | 3.8180 |
| Optimized Rodas5P | 0.1698 | 0.7346 | 0.3647 | 1.2834 | 1.2715 |

The ratio of mean times is 3.01. Each total includes a synchronized
foreground and likelihood evaluation. It excludes proposal generation,
acceptance and the conditional transition. The combined peak reported
by the JAX allocator was 2811 MiB. The two methods share a process.
A per-method memory attribution would require isolated runs.

The change includes the atomic rates, aligned integration and phase
ceiling, as well as local single precision in the full radial projection
and single precision on the smaller angular grid. It does not identify
the effect of any one of these changes.

## Parameter displacements

For each candidate endpoint $j$, compute
$w_{ji}=\exp(\ell_{ji}-\ell_{0i})/
\overline{\exp(\ell_j-\ell_0)}$ relative to the likelihood stored by
the chain. Here $\ell$ denotes the sum of the three log likelihoods.
With a common prior and physical coordinates, the paired estimate for
$j$ minus $k$ is $\overline{(w_j-w_k)x}$. The Monte Carlo error uses
the split-chain effective size of
$w_j(x-\hat\mu_j)-w_k(x-\hat\mu_k)$. All entries below are in units
of the original unweighted sample SD. Uncertainties are paired Monte
Carlo standard errors. These are local reweighting estimates.

| Parameter | Optimized minus baseline | CLASS minus baseline | CLASS minus optimized |
|---|---:|---:|---:|
| omega_b | -0.00493 ± 0.00393 | -0.02744 ± 0.01313 | -0.02251 ± 0.01548 |
| omega_c | +0.00698 ± 0.00360 | -0.00404 ± 0.01344 | -0.01102 ± 0.01584 |
| h | -0.00587 ± 0.00376 | -0.00151 ± 0.01363 | +0.00436 ± 0.01617 |
| tau | -0.00124 ± 0.00377 | -0.01476 ± 0.01243 | -0.01352 ± 0.01487 |
| log amplitude | -0.00082 ± 0.00404 | -0.00114 ± 0.01223 | -0.00032 ± 0.01499 |
| n_s | -0.01504 ± 0.00335 | +0.05327 ± 0.01320 | +0.06831 ± 0.01551 |

The new endpoint changes the centered RMS of the log likelihood
difference to CLASS from 0.2572 to 0.3106. For the optimized minus
baseline comparison the centered RMS is 0.0770 and the largest absolute
change is 0.2525. SimAll values differ by over 1e-9 on three positions.
The Kish fractions relative to the starting sample are 0.9940 for the
optimized endpoint and 0.9323 for CLASS. These fractions ignore
autocorrelation. The measured shift in n_s is small compared with a
posterior SD and resolved relative to its paired MC error.

Using the covariance path and Plik midpoint identity from the original
comparison, the TT band from multipole 1000 to 1499 contributes +0.06667
to CLASS minus baseline and +0.08208 to CLASS minus optimized in n_s.
The full TT contributions are +0.05225 and +0.06801, respectively.
Other bands partially cancel. This is an additive attribution in spectrum
space. Separate controls are needed to locate the numerical cause.
The largest closure residual on the log likelihood was 6.4e-12 or less.

## Recorded coordinates

The retained state x is decoded from the accepted latent coordinates.
The original fused proposal had supplied y to the solver. Tracking all
accepts and rejections reproduces the stored scores exactly. Of the 384
new baseline replays, 309 have identical cosmological coordinates to
the actual original solves. Their maximum absolute score difference is
2.10e-11 or less. The other 75 have a maximum coordinate difference of
two floating point spacings. Among these, 47 have a component change
larger than 1e-7, with a maximum of 0.002315. The differences are
consistent with sensitivity of adaptive calculations to roundoff.
We keep all 384 positions and account for the measured change of
starting weights, including for the baseline. The stricter equality
test remains in effect when no original trajectory is supplied.

## Reproduction

Use a physical CLASS pair directory PAIRS from the previous comparison
and the original sampler directory RUN. The GPU commands run from
research/planck/hmc/forward under the CUDA environment. The CPU analysis
uses the same checkout, with JAX x64 enabled. DATA points to the
extracted Planck baseline. REPLAY must be a new scratch directory.

```bash
export PYTHONPATH="$PWD/../../../..:$PWD/../..:$PWD/..:$PWD"
python recompute.py collect "$PAIRS" positions.npz
python recompute.py run positions.npz "$REPLAY" --data "$DATA"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
python ../reference/paired_endpoints.py "$PAIRS" "$REPLAY" replay-384.json
python ../reference/spectral_shift.py --paired "$PAIRS" --data "$DATA" \
    --replay "$REPLAY" --origin "$RUN" --out native-bands.json
python ../reference/spectral_shift.py --paired "$PAIRS" --data "$DATA" \
    --replay "$REPLAY" --origin "$RUN" --optimized --out optimized-bands.json
```
