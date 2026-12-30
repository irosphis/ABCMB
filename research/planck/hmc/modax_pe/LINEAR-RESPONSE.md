# A position-dependent force using the same sixteen physical Jacobians

[Force kernel](pilot_kicks.py) · [Response construction](response_basis.py) ·
[Checked derivative archive](PILOT-BANK.md) · [Midpoint replay](linear-replay.json) ·
[Discontinuous target](linear-analytic.json)

## Construction

The [fixed-response orbit](PILOT-RESPONSE.md) evaluates the likelihood
derivative at the true endpoint sky. Approximating its pullback with
the same six spectral derivatives everywhere leaves a sizeable residual
along the first four physical directions. Keep the original 16 sets of
derivatives and vary their linear combination with position instead.

Let $x_i$ be the first six physical coordinates of pilot row $i$, and
$J_i$ its mixed modax/Enzyme spectral response with the two primordial
columns included. Compute means $\bar x,\bar J$ and set
$X_{ia}=(x_{ia}-\bar x_a)/s_a$ using each column’s population standard deviation
$s_a$. Using a thin SVD of $X$,

$$
 B_a = s_a^{-1}\sum_i (X^+)_{ai}(J_i-\bar J),
 \quad
 \widehat J(x) = \bar J + \sum_{a=1}^6(x_a-\bar x_a)B_a .
$$

All seven coefficient arrays are fixed before the first momentum draw.
Refuse a degenerate design. Its measured two-norm condition number
for this pilot is 14.59. The matrices need not be a symmetric Hessian.
They describe the **proposal force** only. No spectrum is extrapolated.
Every new endpoint still requires the direct FP64 solver, the moving
projection and the true Planck likelihood including tabulated lowE.

For the actual likelihood derivative $v=\partial_C\log L(x,C(x))$,
compute all seven products $B_a^T v$ first, including $B_0=\bar J$.
Apply the six weights to a 7 by 6 array for each row. This avoids
materializing a new Jacobian for each chain or differentiating a
second time. The coefficient storage is 3,372,096 bytes at 4 spectra,
2509 slots and FP64. Nuisance, prior, lowE secant and coordinate
transform terms are still position dependent. A conditional foreground
move refreshes the pullback at its selected state.

The [same symmetric momentum translations and Gaussian rotation](PILOT-RESPONSE.md)
have unit Jacobian for every fixed position-only force. Reversing
momentum inverts the proposal. MH uses both kinetic energies and the
full transformed posterior. The tests include a response with nonzero
curl, round-trip and volume checks, independent rows, verification
against an explicitly formed Jacobian and a singular pilot. The initial
basis is covered by the restart signature. Replay also reconstructs
the basis from the raw pilot columns.

## Evidence on unseen trajectories

At the 1,536 saved interior positions of [the two-step run](PHYSICAL-HMC.md)
the score, physical sky, thermodynamics, metric and pointwise derivatives
were all held fixed. The reference here is the measured mixed force.
RMS is the root mean square of the Euclidean error **after** whitening
and removing the unit Gaussian force. These errors are absolute.

| Coordinates | Measured residual RMS | Mean response error | Affine response error | Affine cosine |
| --- | ---: | ---: | ---: | ---: |
| Four dynamical | 0.55587 | 0.40467 | 0.06639 | 0.99284 |
| Two primordial | 0.40998 | 0.05247 | 0.00479 | 0.99993 |
| Three calibrations | 0.51592 | < 1e-10 | < 1e-10 | 1.00000 |
| All nine | 0.86212 | 0.40805 | 0.06657 | 0.99701 |

The maximum absolute score discrepancy was below $6.37\times10^{-12}$.
The sixfold reduction is in force error. Sampling throughput and
agreement with CLASS require independent measurements.

For a discontinuous two-coordinate test add off-diagonal slopes
$0.23,-0.14$ to the deliberately biased response. Of 65,536 transitions,
48,444 were accepted. The sign-match frequency was $0.22995\pm0.00193$
against $0.23148$ exact. The cross moment was $-0.34724$ against
$-0.34190$ exact.

## Reproduction

Add `--linear-response` to the response schedule for a new production
run. The same derivative archive can drive both options. The CLI below
uses x64 CPU JAX, a path to the original stream directory and the data
directory used by the physical driver.

```bash
python -m modax_pe.response_replay "$STREAM" "$DATA" linear-replay.json \
  --discard 128 --linear-response
python -m modax_pe.check_timescale linear-analytic.json \
  --separate-foreground --pilot-kicks --linear-response
python -m pytest -q modax_pe/test_response_basis.py modax_pe/test_pilot_kicks.py
```

## Paired physical chains on T4

[Measurements](pilot-pair-t4.json) · [Corner](https://drive.google.com/file/d/1z4_dyXIchFIWLwpcXWRUaE-tJLixDzHH/view) ·
[CLASS comparison](https://drive.google.com/file/d/1QX_3CiAg0V1GEIriE1Zi55hTia4mkI_Y/view) ·
[Measured revision](https://github.com/irosphis/ABCMB/tree/bd3c4ace665c37b42598f4479204774489cd17ff)

We compared the mean and affine responses in separate 16-chain runs
of 512 transitions. Both discarded the first 128 rounds. We verified
the hashes of the pilot bank, origin and metric. The **entire**
sequence of initial momenta and random keys agreed. This gives a paired
experiment. Never combine these samples as independent chains.
Both used a 16-wide physical modax solve and the full
[ordered projection with two optical kernels](../projection/PANELS.md).
Only the proposal response differs. Each acceptance calculation used
the moving FP64 sky at the trial position, all foreground terms, Plik,
Commander and raw SimAll. There was no lensing reconstruction likelihood.

| Measurement | Mean response | Affine response |
| --- | ---: | ---: |
| Primary proposals accepted out of 8,192 | 6,323 | 6,389 |
| Absolute log acceptance ratio, median | 0.3683 | 0.3647 |
| Absolute log acceptance ratio, 99th percentile | 2.448 | 1.885 |
| Log acceptance ratio RMS | 0.7358 | 0.6289 |
| Decisions changed if SimAll were omitted from the ratio | 2,144 | 2,037 |
| Mean squared cosmological jump per dimension | 1.3332 | 1.3850 |
| Warm seconds per 16 proposals | 3.6743 | 3.4509 |
| Physical endpoint probe, seconds per 16 | 3.2789 | 3.0745 |
| Scan compilation, s | 55.96 | 58.21 |
| Solver process to final sample, s | 2,333.42 | 2,227.44 |
| Peak sampled board memory, MiB | 5,075 | 5,081 |
| Maximum rank split R-hat, 27 parameters | 1.00491 | 1.00397 |
| Minimum bulk ESS | 2,198 | 2,159 |
| Minimum tail ESS | 2,050 | 2,092 |
| Minimum bulk ESS/s with bank available | 0.942 | 0.969 |
| Minimum bulk ESS/s charging original derivative call | 0.798 | 0.815 |

The jump statistic uses consecutive retained states, including repeats,
whitened by the same six-coordinate CLASS covariance. The paired change
was $+0.0518 \pm 0.0137$ per dimension. Thirteen of sixteen chains showed
an increase. The acceptance fraction rose by $0.81 \pm 0.56$ percentage
points. Errors are sample standard errors across matched chain IDs,
conditional on the shared bank. A better direction at a single position
does not ensure an equally large gain in the finite trajectory. Here
the 99th percentile of the energy error fell considerably while the
median barely moved.

The common physical endpoint itself ran 0.204 s faster on the second
allocation, accounting for most of the 0.223 s difference between warm
rounds. The comparison cannot attribute that speed difference to
the affine formula. The minimum bulk ESS fell slightly. We retained
the affine option for the next population experiment on the strength
of its smaller large errors and larger paired movement.

The 421.17 s charge is the one-time physical derivative evaluation
recorded in the [source pilot](PILOT-RESPONSE.md). The reuse rate
excludes this charge. The second rate includes it once per experiment.
Both rates include the rest of the current solver process through
the last sample. Neither includes cloud provisioning or file transfer.

The 128 reverse paths in each arm had maximum coordinate errors below
$4.45\times10^{-16}$ and absolute log-ratio closure errors below
$3.14\times10^{-6}$. No reverse SimAll value changed. CPU Cobaya/clipy
rescored 2,096 saved rows per arm within $6.83\times10^{-12}$ per
component. The saved impulse replay covered 1,024 positions per arm,
with maximum absolute response error below $3.01\times10^{-13}$.
This last check reproduces the chosen approximation. The earlier
independent physical Jacobian comparison measures its actual error.

### Exact commands and records

Use the [physical driver](RUN.md) with the verified bank and a fresh
output directory for each run. Supply the original bank digest from the
numeric record. Add **--linear-response** only for the second arm.

~~~bash
python "$HMC/modax_pe/physical_run.py" response "$WORK" \
  --positions "$POSITIONS" --data "$DATA" --seed 453112 \
  --pilot-bank pilot.npz --bank-sha256 "$PIN" --wide-endpoint \
  --endpoint-sky ordered-combined --blocks 64
~~~

Mean response archives

[Part 1 of 3](https://drive.google.com/file/d/1Rmzt38q5ccTakoRfHHxatgwWHvZGkVzM/view) ·
[Part 2 of 3](https://drive.google.com/file/d/1AsgyygAjI_TzJVu-Q3wCUnj6UQF5KAo2/view) ·
[Part 3 of 3](https://drive.google.com/file/d/1y1HKwAAiKdxF8bbfuP54mHip0WD2Qv_b/view)

Affine response archives

[Part 1 of 4](https://drive.google.com/file/d/1tfJD8JV0qy6c71HGKIeQH0MDQZ7nUe3C/view) ·
[Part 2 of 4](https://drive.google.com/file/d/1uAJ3Izo2MkyYtwBDriCC4-ngIIR5hjcj/view) ·
[Part 3 of 4](https://drive.google.com/file/d/1u3PRg4v2Hqqy6AKOpXER_FPlNWY84fFL/view) ·
[Part 4 of 4](https://drive.google.com/file/d/1rTzWj_ki3BE4Ax4Lpi0e6GZEB0ijfJLq/view)
