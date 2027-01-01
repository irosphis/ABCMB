# Separating time savings from shifts in the Planck posterior

[Sampling runs](INFERENCE.md) · [Five-field replay](GROWTH-GUARD.md) · [CLASS resolution](optical-resolution.json) · [Calculation](profile_effects.mjs) · [Numbers](profile-effects.json)

## Which setting to run

Use `combined164` with Kvaerno3 to reproduce the measured split sampler.
It gives 35.05 warm proposals per second on a T4. Use `direct164` to
isolate the storage saving while keeping the more restrictive time-step
rule. It has a measured value replay and a new sampling entry point.
Its end-to-end sampling cost is still unknown. The [live-gradient run](BAND-HMC.md)
uses three physical force evaluations and a different transition.

## Where the remaining cost lies

Each entry below uses 16 different parameter vectors. Times are the
mean per synchronized call, in milliseconds, after warmup. All ABCMB
arms come from one [four-way experiment](growth-t4.json). Conditional
DISCO-CMB ran in another T4 session on the same input bank and received
the ABCMB reionization midpoint. The physical approximations differ.
These numbers cover device evolution, projection and likelihood scoring.
They exclude host production, transfers, compilation and chain updates.

| Model | Evolution | Projection and score | Sum | Time / DISCO | RMS vs tight CLASS |
|---|---:|---:|---:|---:|---:|
| weighted164 | 253.24 | 90.03 | 343.28 | 2.180 | 0.05213 |
| guarded164 | 196.34 | 91.85 | 288.19 | 1.830 | 0.07135 |
| direct164 | 229.05 | 74.51 | 303.56 | 1.927 | 0.05213 |
| combined164 | 173.06 | 73.83 | 246.89 | 1.568 | 0.07135 |
| Conditional DISCO-CMB | 110.62 | 46.88 | 157.49 | 1.000 | 0.88839 |

The final column is the standard deviation of the *difference* in
total log likelihood across the 1,152 positions. An arbitrary additive
offset drops out. It measures the variation across one bank, with
a shared clipy likelihood. It cannot establish absolute solver accuracy.

Changing only the saved fields from 25 to five reduced the external
FP64 history from 262.40 to 52.48 MB. Both arms attempted 86,076,816
steps with 2,467,688 rejections in the replay. The centered RMS of
their score difference was 0.000144. Changing the early step rule as
well saved a further 56.67 ms but raised this RMS to 0.02439. The five-field path supports either step rule.

For `combined164`, 62.44 of the remaining 89.39 ms are in evolution
and 26.95 ms are in projection and scoring. Even matching DISCO on
projection would leave a device ratio of 1.40. In a separate
[thermal replay](THERMAL-RODAS.md) Kvaerno3 cost 301.72 ms per
16 models on the CPU, against 232.17 ms of GPU work. Reducing the
device times alone can expose more of that host cost.

## Do the chains move in the same direction as the fixed-input test?

Each of four matched runs kept 288 observations on each of 32 chains.
The input seeds, response bank, pilot and discard are identical.
We first reproduce the archived mean and SD of all 27 parameters in
each CSV, then compare means by chain index. With $d_c$ the difference
between the two retained means in chain $c$, the reported paired
standard error is

$$
 s_{\bar d} = \sqrt{\frac{\sum_c(d_c-\bar d)^2}{32\,(32-1)}}.
$$

A chain is the unit of replication. Within-chain autocorrelation
is retained. The estimates condition on common warmup choices, and
the fitted frames themselves can differ. Each run uses a shared
metric fitted to its discarded prefix. A single matched seed cannot
measure between-seed variation of that fit. The two runs also diverge
after different decisions, so the CSV contrasts include sampling noise.

The fixed-input replay uses normalized importance weights on a different,
common 1,152-position bank. It isolates changes of numerical target
while holding the coordinates fixed. Both estimates below divide by
the same unweighted bank SD per parameter. Each column is the later
model minus the earlier model.

| Change | Parameter | Paired chain means | Paired SE | Replay | Replay MCSE |
|---|---|---:|---:|---:|---:|
| Band 200 to weighted 164 | $h$ | -0.01222 | 0.00650 | -0.00013 | 0.00018 |
| Band 200 to weighted 164 | $n_s$ | -0.00351 | 0.00925 | -0.00084 | 0.00019 |
| Weighted to combined | $h$ | 0.01413 | 0.00679 | 0.00081 | 0.00079 |
| Weighted to combined | $n_s$ | 0.00567 | 0.00819 | -0.00147 | 0.00076 |
| Kvaerno3 to hydrogen Rodas5P | $h$ | -0.00534 | 0.00575 | 0.00001 | 0.00008 |
| Kvaerno3 to hydrogen Rodas5P | $n_s$ | -0.01385 | 0.00620 | -0.00007 | 0.00008 |

Across the six cosmological parameters the largest absolute chain
difference between band 200 and combined 164 was 0.0062 bank SD. The
absolute paired differences divided by their own SE were all below
0.70. This lack of sensitivity in a finite chain is why the fixed-input
replay matters. For example, changing hydrogen yielded a chain difference
of about 2.24 paired SE in tilt. The same-position estimate was two
orders of magnitude smaller. The trajectories had different main
acceptance flags on 917 of 9,216 retained rounds across the chains.
Each flag refers to its own path and candidate.

## Splitting the reference difference

Let $B$ and $T$ denote the original and tightened CLASS calculations,
and $A$ the ABCMB endpoint. For each parameter use

$$
 \Delta_{\rm chain} = (\hat\mu_A-\hat\mu_B)/s_{\rm bank},\qquad
 R = \Delta_{\rm chain} -
 (\tilde\mu_T-\tilde\mu_B)/s_{\rm bank} -
 (\tilde\mu_A-\tilde\mu_T)/s_{\rm bank}.
$$

Hats denote actual chain means. Tildes denote importance estimates on
the common bank. The last two contributions use the [CLASS resolution
replay](optical-resolution.json) and [hydrogen replay](thermal-sky-t4.json).
The calculation checks matching input digests across the device records
and a shared weighted-164 contrast against the resolution record. The
same scale throughout this table differs slightly from the individual
posterior widths used in the [inference report](INFERENCE.md).

| Parameter | Tight − base CLASS | Kvaerno3 − tight | Kvaerno3 chain − base | Kvaerno3 R | Hydrogen − tight | Hydrogen chain − base | Hydrogen R |
|---|---:|---:|---:|---:|---:|---:|---:|
| omega_b | -0.01201 | 0.00212 | 0.00351 | 0.01340 | 0.00209 | 0.00255 | 0.01247 |
| omega_c | 0.04300 | 0.00026 | 0.03816 | -0.00509 | 0.00026 | 0.04467 | 0.00141 |
| h | -0.05767 | 0.00319 | -0.04464 | 0.00983 | 0.00320 | -0.04998 | 0.00449 |
| tau | 0.01454 | 0.00795 | 0.03257 | 0.01007 | 0.00807 | 0.02971 | 0.00711 |
| ln1e10As | 0.01740 | 0.00303 | 0.02872 | 0.00829 | 0.00316 | 0.03005 | 0.00949 |
| ns | -0.08588 | -0.00112 | -0.07006 | 0.01693 | -0.00119 | -0.08392 | 0.00315 |

For tilt the CLASS resolution term is −0.08588 ± 0.00796 bank SD.
The hydrogen endpoint differs from tightened CLASS by −0.00119 ±
0.00231. The original direct chain comparison gives −0.08392 ± 0.02477
for that arm. The change of CLASS settings accounts for the scale and
sign of the observed discrepancy. These terms share samples. Their
errors must not be combined in quadrature. The largest absolute
remainder was 0.01693 in these units. A new independent tight CLASS
posterior is still needed to test the inference at this precision.

## Reproduction

Download the original names into one directory with the owner's access.
The analysis needs no CUDA, JAX or likelihood installation.

- [Band 200 CSV](https://drive.google.com/file/d/1FPxrhmSf3t-wXazpy1M7h_83gEEaebEx/view)
- [Weighted 164 CSV](https://drive.google.com/file/d/1zAQiowyfvbgVIMBWL6paVSOdM389kvJa/view)
- [Combined 164 CSV](https://drive.google.com/file/d/15xVIMgjfRUCo9KxFwtI-TU6rOERrC6K8/view)
- [Hydrogen CSV](https://drive.google.com/file/d/1UEInWEaY3ynKG4YpNsKkZ3N8GNeu2o6d/view)

~~~bash
cd research/planck/hmc/modax_pe
node profile_effects.mjs "$DRAWS" > local.json
diff -u profile-effects.json local.json
~~~

The numerical code was executed in V8 with the source files supplied
in memory. The Node filesystem wrapper is included for reproduction.
Different engines can differ at the last decimal place. The script
also checks all 108 saved means and standard deviations before pairing.
