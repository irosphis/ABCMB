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
