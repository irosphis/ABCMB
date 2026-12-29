# Where does the CLASS change enter the posterior?

[Full paired replays and coordinate audit](REPLAY.md) | [Driver](paired_posterior.py) | [All matched positions](paired-384.json) | [Spectral audit](paired-bands.json) | [Original run](DIRECT.md) | [Target](README.md)

We ran CLASS through an independent Cobaya process at 384 distinct
positions of the direct ABCMB chain. The largest measured shift was
+0.053 posterior standard deviations in the scalar tilt. The paired
Monte Carlo standard error was 0.013. This is a small but measurable
difference for this sample. The source chain still mixes slowly in
some foreground parameters. Reweighting that chain cannot diagnose
unsampled tails or replace a separate reference run.

## Calculation

Take all four **retained** states every 16 rounds from 528 to 2048
inclusive, after discarding 512 rounds. A rejection retains the previous
position. At fixed cosmology and foreground parameters, let $d$ be the
sum of the three CLASS log likelihoods minus their ABCMB counterparts.
The log prior difference is constant to $10^{-9}$. We checked this
separately and omitted that constant. Both routes use Plik TTTEEE,
Commander and the original discrete SimAll table, with CMB lensing in
the spectra and no lens reconstruction likelihood.

With $w_i = e^{d_i}/\overline{e^d}$, the estimated displacement is
$\overline{w x} - \bar{x}$. We estimate its Monte Carlo error using
the split-chain effective size of the paired influence values
$w_i(x_i-\overline{w x})-(x_i-\bar x)$. Both columns use the original
sample SD as the unit.

| Parameter | CLASS minus ABCMB | Paired MCSE |
| --- | ---: | ---: |
| omega_b | -0.0275 | 0.0131 |
| omega_c | -0.0040 | 0.0134 |
| h | -0.0015 | 0.0136 |
| tau | -0.0148 | 0.0124 |
| ln(10^10 A_s) | -0.0012 | 0.0122 |
| n_s | +0.0533 | 0.0132 |

The centered RMS of $d$ is 0.2572. The corresponding values for
Plik, Commander and SimAll are 0.25695, 0.00340 and 0.00458.
SimAll changed in 266 evaluations. The Kish fraction from likelihood
weights alone is 0.9323. The largest normalized weight is 0.6283%.
These weight diagnostics ignore autocorrelation. The 384 CLASS calls
took 7,488 seconds on a host also running four independent chains.
Use dedicated measurements for speed comparisons.

## Attribution to multipoles

At fixed nuisance parameters Plik is quadratic in the spectra. For
$C_0$ and $C_1$ from the two solvers, the contribution from band $B$ is

$$
d_B = \sum_{(X,\ell)\in B} (C_1-C_0)_{X\ell}
  \partial_{X\ell}\log L_{\rm Plik}((C_0+C_1)/2).
$$

The midpoint identity includes the full Plik covariance. It assigns
terms under one convention, without claiming that the bands are
independent. Use direct differences for Commander and SimAll. The
exact change of the weighted mean can then be split along a chosen
path by integrating $\operatorname{Cov}_{s}(x,d_B)$ over $s$ from
zero to one, with probability proportional to $\exp(s d)$. For a
different starting solver we include its log density ratio to the
original solver in the exponent. We use 16 Gauss-Legendre nodes and
check the sum against the direct change of normalized means.

The original chain saved proposal spectra at sparse intervals. Only
89 matched **accepted** proposals are available for this initial
spectral check. Their tilt shift is +0.05157 SD, with TT +0.04651,
EE +0.01225, TE -0.00991, Commander +0.00298 and SimAll -0.00025.
TT at multipoles 1000 to 1499 contributes +0.06453 and other bands
partly cancel it. Maximum log likelihood closure error is
$5.8\times10^{-12}$. Selection by acceptance can bias these numbers.
The full matched replay below avoids this selection.

## Reproduction

The driver validates all saved decisions. Start with a fresh directory
for each chain archive. Repeating the command resumes the calculation
only if positions and scores match exactly. With just `--out` the driver
summarizes existing records, using a multiple of four and at least 12
records per chain. The JSON also includes the linear responses from
each likelihood alone. They can differ from finite path contributions.
The two routes share data and related clipy implementations. CLASS
provides an independent theory calculation.

Run the first command in the isolated CPU environment described in
[the reference instructions](README.md). Run the next two in the JAX
environment from the Planck directory with both that directory and
`hmc` on the module path. Include the repository root as well.

```sh
CLIPY_NOJAX=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/hmc" \
    python hmc/reference/paired_posterior.py --gpu "$RUN" --data "$DATA" --out "$PAIRS"
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python hmc/reference/spectral_shift.py \
    --paired "$PAIRS" --data "$DATA" --audit "$RUN" --out bands.json
python hmc/forward/recompute.py collect "$PAIRS" positions.npz
```

For the full replay, run the first command below on CUDA with x64
enabled. Run the second command in CPU JAX. Add `--optimized` to it
to measure the shift from the alternate endpoint to CLASS.

```sh
python hmc/forward/recompute.py run positions.npz "$REPLAY" --data "$DATA"
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python hmc/reference/spectral_shift.py \
    --paired "$PAIRS" --data "$DATA" --replay "$REPLAY" --origin "$RUN" --out full.json
```

## Physical split and direct trajectories

For the newer [stream sampler](../modax_pe/STREAM.md), the last proposal
in a saved sky file is a **conditional candidate**. Its spectrum is
already the one retained by the HMC decision. Its foreground amplitudes
might still be rejected. Pair that spectrum with the final physical
state and log likelihood stored in the block file, including both
rejections. The [stream driver](paired_stream.py) verifies both choices
against the preceding checkpoint before running CLASS.

Use the reference environment in a separate process. Run after the
independent block and reverse audit. Here HMC is the absolute path to
the parent of this directory and STREAM is the completed out/stream
directory. The source must have a double-precision target, foreground
refreshes and a multiple of 16 complete blocks.

```bash
export PYTHONPATH="$HMC:$HMC/reference:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CLIPY_NOJAX=1
python "$HMC/reference/paired_stream.py" "$STREAM" "$DATA" paired
```

With 64 blocks of eight rounds, the prescribed selection includes
rounds 129, 137, ..., 505 of every chain. The output gives the paired
influence errors defined above, maximum component replay errors and
absolute spectral differences in microkelvin squared for multipoles
2 through 2508. These comparisons condition on the actual sampled
positions. Use the separate chain diagnostics to judge mixing.
