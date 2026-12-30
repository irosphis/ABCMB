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
