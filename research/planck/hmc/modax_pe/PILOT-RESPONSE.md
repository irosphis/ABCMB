# A fixed physical response for endpoint kicks

[Kernel](pilot_kicks.py) · [Driver](pilot_launch.py) · [Physical replay](pilot-replay.json)
· [Analytic check](pilot-analytic.json) · [Orbit tests](test_pilot_kicks.py)

## Which computation is reusable?

The full [two-kick calculation](PHYSICAL-HMC.md) integrates sensitivities
at two interior points and solves the primal problem a third time for
acceptance. In the [nine-coordinate method](CORE.md), the expensive
force supplies a small correction to an exactly integrated reference
Gaussian. This permits a different separation. Compute the response
of the spectra to the physical parameters once during initialization.
Use that fixed matrix for the **proposal**. Compute the true sky for
every proposed endpoint by calling the FP64 solver at the new parameters.

Let $C(x)$ denote the lensed spectrum, $x=D(z)$ the physical parameter
map including the chain shift and triangular factor, and $J_D$ its
Jacobian. The pilot contains $m$ physical cosmologies. Define

$$
 B=\frac1m\sum_{i=1}^m\partial_{x_{1:6}} C_{\mathrm{pilot}}(x_i),
 \qquad
 g(z)=J_D^T\!\left(\partial_x\ell+
          \begin{bmatrix} B^T\partial_C\ell \\ 0_{21}\end{bmatrix}\right)
      +\nabla_z\log|\det J_D|.
$$

The pilot uses ABCMB time evolution, the mixed modax/Enzyme derivative
path and the two primordial derivatives. The 16 initial cosmologies
come from the independent pilot. The spectral score and direct
nuisance and prior terms are evaluated at $(x,C(x))$. A one-bin
SimAll secant may contribute to the force. No Taylor prediction of
a spectrum enters any likelihood. The matrix $B$ remains fixed during
the entire run, including after rejections and restarts. The pilot
columns and their mean are saved and the latter is bound to the
checkpoint signature. This force is approximate, can have nonzero
curl and is unsuitable as a reported pointwise physical gradient.

## A reversible update

Use the active block of the [triangular metric](CORE.md).
Let $P$ project onto the first nine whitened coordinates and let
$a$ be the center in this basis. Set $r(z)=P(g(z)+z-a)$.
One proposal with angle $h$ is

$$
 p_* = p+\tfrac h2 r(z),\qquad
 (z',p_{**})=R_h(z,p_*),\qquad
 p'=p_{**}+\tfrac h2 r(z').
$$

Here $R_h$ rotates $(z-a,p)$ in the active block and fixes the other
18 coordinates and momenta. Each translation at fixed position has
unit volume, even for a discontinuous residual. Momentum reversal
conjugates each translation or rotation to its inverse. Their
symmetric composition is therefore reversible with unit Jacobian.
Apply the usual kinetic energy correction with the full FP64
log posterior, the original SimAll lookup and the true transform
Jacobian. The starting force is retained from the previous transition.
The end force consumes the same FP64 sky as the MH score.

After this test, the [foreground MH kernel](CONDITIONAL.md) may
change 18 amplitudes. Reuse the selected sky but recompute the force
for the new nuisance parameters. A stale force would break the next
proposal's reverse law. The sky and force in the checkpoint always
belong to the retained physical state. The trajectory does not
interleave a non-existent midpoint job. Independent pairs of endpoint
backgrounds can still be prepared on the CPU ahead of the GPU.

## Checks before running on a GPU

The [baseline archive](PHYSICAL-HMC.md) retains the two interior
queries of the first orbit of each block. Starting at round 129,
48 blocks give 1,536 query points, including later rejections.
Evaluate the fixed matrix and the measured physical derivative at the
same mixed-precision sky. The following numbers refer to the residual
in whitened coordinates, not to fractional errors in the true force.
RMS is the square root of the mean squared vector norm. The cosine is
taken after concatenating all points.

| Coordinates | Measured RMS | Fixed RMS | RMS difference | Cosine |
| --- | ---: | ---: | ---: | ---: |
| Four dynamical | 0.55587 | 0.56715 | 0.40467 | 0.74049 |
| Two primordial | 0.40998 | 0.41336 | 0.05247 | 0.99191 |
| Three calibrations | 0.51592 | 0.51592 | < 1e-10 | 1.00000 |
| All nine | 0.86212 | 0.87104 | 0.40805 | 0.88919 |

The largest component-score difference on CPU replay was below
$6.37\times10^{-12}$. This checks identical score inputs. It says
nothing about acceptance or effective sampling speed.

The [discontinuous test](check_timescale.py) uses the two-variable
sign target of the [core experiment](CORE.md). Its physical response
in the first two coordinates is $(1,0)$. Force the proposed map to
use $(0.84,-0.36)$ instead. Among 65,536 retained transitions the
kernel accepted 48,782. The sign-match frequency was $0.22995\pm
0.00193$ (exact $0.23148$) and the mean product was $-0.34869\pm
0.00361$ (exact $-0.34190$). The standard errors use independent
chain means. The separate test with physical foreground bounds checks
both MH decisions, reverse trajectories and bitwise restart.

## Reproduction

Use the [driver environment and pilot](RUN.md). The first command
takes the two-kick output folder or a completed fixed-response
stream. For the latter, omit the discard option to check every
archived sky, including the foreground refresh. These CPU commands
need a separate interpreter process from Cobaya.

~~~bash
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.response_replay \
  "$BASE/out/stream" "$DATA" replay.json --discard 128
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.check_timescale \
  analytic.json --separate-foreground --pilot-kicks
python "$HMC/modax_pe/physical_run.py" response "$WORK" \
  --positions "$POSITIONS" --data "$DATA"
~~~

## Planck 2018 on one Tesla T4

[Run 070f7dd](https://github.com/irosphis/ABCMB/tree/070f7dd113f6cb26f642b7f0ca69c8e490708f54) ·
[Posterior and diagnostics](pilot-t4.json) · [Kick audit](pilot-t4-check.json) ·
[Corner plot](https://drive.google.com/file/d/1fjYHEETvN5TI3AGWev_8K9gG0SEyclsR/view) ·
[CLASS overlay](https://drive.google.com/file/d/1Lc22YCHoGG-2FW2PqHzibUTjZHslXOQh/view)

This run used the **mean** physical pilot response, with fresh modax
and Enzyme preparation. The [affine variant](LINEAR-RESPONSE.md)
is a separate proposal. Sixteen chains each made 512 transitions.
Discarding 128 rounds per chain leaves 6,144 samples. The transition
uses one new FP64 ABCMB solve per proposal and a separate conditional
update using the retained sky. The target includes full Plik TTTEEE,
Commander TT, raw SimAll EE and the complete 27-parameter prior, with lensed spectra
and no reconstruction data. See the [reference configuration](../reference/README.md)
for the shared linear-theory assumptions, including uniform h.

| Quantity | Two gradients | Four kicks on one gradient | Pilot response |
| --- | ---: | ---: | ---: |
| Warm seconds per 16 chains | 15.957 | 10.294 | 4.633 |
| Wall seconds through last draw | 9259.92 | 6358.17 | 3440.72 |
| Min bulk ESS per wall second | 0.195 | 0.292 | 0.595 |
| Min tail ESS per wall second | 0.277 | 0.228 | 0.564 |
| Max rank split R-hat | 1.00514 | 1.00666 | 1.00480 |
| HMC accepted | 7354 | 7486 | 6341 |

Relative to [four kicks](SCHEDULES.md), the minimum bulk rate rose
2.04 times. The angle, active coordinates, seed and proposal all
changed together. This comparison concerns complete schedules and
cannot attribute the gain to the physical response alone. The slowest
bulk parameter is the tilt (2,047) and the slowest tail is the cold
dark matter density (1,940). The full 27-coordinate analysis includes
the nuisance parameters. The sampler spent 421.17 seconds on its first
joint pilot, 54.62 s compiling the scan after lowering, 1,097.82 s
through the first eight transitions per chain and peaked at 9,441 MiB.
The total clock starts at sampler initialization. It excludes Colab
allocation, package installation, file upload and subsequent checks.

| Parameter | Mean | SD | MCSE | Mean minus CLASS in pooled MCSE |
| --- | ---: | ---: | ---: | ---: |
| omega_b | 0.0223471 | 0.0001529 | 0.0000033 | +0.50 |
| omega_c | 0.120062 | 0.001365 | 0.000030 | −1.12 |
| H0 in km/s/Mpc | 67.321 | 0.604 | 0.013 | +1.11 |
| tau | 0.05476 | 0.00787 | 0.00013 | +1.73 |
| ln(10^10 As) | 3.04464 | 0.01602 | 0.00026 | +0.66 |
| ns | 0.96410 | 0.00442 | 0.00010 | +0.13 |

The independent Cobaya process rescored 2,096 archived skies, with
maximum absolute component difference below 6.60e-12. Both interfaces
use clipy. The CPU transition replay checked 8,192 HMC decisions and
8,192 conditional decisions. Removing the raw lowE log-ratio term from
the recorded test would change 2,144 decisions at fixed proposals
and uniforms. Across 128 reverse trajectories, the maximum position
error was 4.45e-16 or less, the maximum absolute MH log-ratio error
was 1.75e-5 or less, and there were no lowE mismatches. In the CPU
force replay, the largest errors over 1,024 archived endpoint kicks
and 1,024 retained-state refreshes were below 3e-13 each. This last
comparison verifies the implementation of the fixed proposal. It
does not test its accuracy against a fresh physical Jacobian.

The [numerical CLASS comparison](../reference/PHYSICAL-PAIRS.md)
is essential when interpreting differences below the noise of the
independent posterior estimates. The two theory codes use different
numerical algorithms and recombination implementations.

### Run archive

Extract all three ZIP files into the same directory. The numeric
records include the physical columns, checkpoints, retained chains,
device telemetry and first trajectory skies. They exclude the Planck
data, credentials, and machine-specific compilation caches.

[Part 1 of 3](https://drive.google.com/file/d/1vlfYPGYQdRmLVYj4UEZTxNJ5MXdfJ_nI/view) ·
[Part 2 of 3](https://drive.google.com/file/d/1U998nyLXDumBtLNNBRMw0M8mNyzEBVdM/view) ·
[Part 3 of 3](https://drive.google.com/file/d/1E-_8rWcgl0wqfZwdR9XiWA_tyJqzIW9G/view)
