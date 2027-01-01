# One live physical derivative per proposal

[Rotation](live_rotation.py) · [Reversibility tests](test_live_rotation.py) ·
[Grouped control](GROUPED-HMC.md) · [Independent density check](endpoint_balance.py)

**Experimental.** A 32-chain GPU measurement and a completed end-to-end
replay are pending. Counts below describe the schedule.

## What changes

The direct control uses three velocity Verlet drifts. Conditional on
its retained force, each proposal needs three new joint evaluations.
The alternative applies a reference Gaussian rotation between two
residual kicks. The first kick uses the force retained at the current
position. One fresh ABCMB solve supplies the proposed **sky, six
spectral derivatives and original Planck score together**. The same
result supplies the terminal kick and the Metropolis test. No new
value-only solve is needed. The proposal retains no fitted spectral
derivative bank, fixed simulator or network.

This experiment shares the mechanical rotation with the [fitted
split sampler](ACTIVE-FRAME.md). It keeps live spectral derivatives
from [modax and Enzyme](LIVE-SOURCES.md). The current sky and its
derivatives stay together on rejection. When the foreground move
changes only nuisance parameters, the derivative of the likelihood
is refreshed against the retained physical columns. The new kick
then corresponds to the new nuisance state.

## Invariance with a discontinuous likelihood

Use the original transformed density including the prior and the
change of variables. Write $q$ for the nine active coordinates and
$w$ for the other 18 coordinates in the whitened basis. The root is
block triangular, so changing only $w$ leaves the six theory inputs
and the three active calibration parameters unchanged. Within a
trajectory $w$ is fixed. For a **frozen** center $m$ and lower
triangular $B$ put $u=B^{-1}(q-m)$. The per-chain origin is included
in $m$. The determinant of this affine change is constant.

For force $g$ in the active coordinates, define
$r(u)=B^\mathsf{T}g(q,w)+u$. With $C=\cos t$, $S=\sin t$ apply

$$
a=p+\tfrac12 t r(u),\qquad
v=C u+S a,\qquad
b=C a-S u,\qquad
p'=b+\tfrac12 t r(v).
$$

Both kicks are translations of momentum at fixed position. They
preserve Lebesgue measure even if the force is piecewise defined.
The rotation preserves volume, and negating momentum conjugates the
symmetric composition to its inverse. In exact arithmetic the
deterministic proposal including the momentum flip is an involution.
Accept with log ratio

$$
\log\pi(m+Bv,w)-\log\pi(q,w)
+\tfrac12(\lVert p\rVert^2-\lVert p'\rVert^2).
$$

Both target values include full Plik TTTEEE, Commander TT and the
original SimAll EE likelihood table. Only the proposal uses the
one-bin lowE secant. This step requires no derivative of that table.
The numerical target is the chosen mixed-precision ABCMB discretization.
Accuracy against higher-resolution CLASS requires a separate measurement.

A further check uses the proposal density for $0<t<\pi$. Reconstruct

$$
p_{uv}=(v-Cu)/S-\tfrac12 t r(u),\qquad
p_{vu}=(u-Cv)/S-\tfrac12 t r(v).
$$

The Gaussian density ratio of these two innovations independently
reconstructs the MH correction. All factors of $S$ and $\det B$ cancel.
Numerical differences from freshly rerunning the physical solve are
checked separately on the last block.

## Independent check of the equations

A separate double-precision calculation used a Gaussian with a factor of
one third for a positive first coordinate, a non-diagonal active frame
and a shear into an inactive coordinate. Over 8,192 initial states the
largest return error after two momentum-flipped maps was 1.12e-15 or
less. The largest difference between the energy and Gaussian proposal
log ratios was 1.07e-14 or less. A centered numerical Jacobian of the
22-dimensional map gave an absolute determinant of 0.9999999999975.

On the one-dimensional step target described below, 24,576 proposals
gave acceptance 0.7473. After discarding 32 rounds per chain the positive
fraction was 0.2511 and the mean was −0.3930. These checks run the
equations independently of JAX. They provide no timing or accuracy
estimate for the physical solver. The exact branch still needs its
Python tests and a GPU run.

The [conditional integration test](test_conditional_step.py) exercises
the cache under mixed acceptances, the score after a foreground move,
the frozen frame, the trajectory replay and a checkpoint restart.
It uses the physical coordinate transforms and an analytic sky.

## Matched design

The 32-chain test uses $t=\pi/2$. It fits the frame using the first
48 discarded rounds and freezes it before round 49. The remaining
16 discarded rounds and 192 retained rounds use the frozen frame.
The trajectory needs one group of eight per eight chains and four
groups per round. There are 8,192 endpoint-and-Jacobian evaluations
in the sampling blocks, compared with 24,576 for the three-drift
arm. This work count excludes compilation, initialization and
post-run audits. The smaller count does not determine ESS per second.

Use the [run guide](RUN.md) to supply the inputs. The option is
independent of the solver approximation and disabled by default.

~~~bash
bash research/planck/hmc/modax_pe/planck2018.sh live164 "$INPUTS" "$WORK" \
    --chains 32 --blocks 32 --passive-tau apply --thermal-rodas binary \
    --response-optics sources --live-rotation --warm-frame 48 --install
~~~

The launcher writes the CPU proposal-density replay to
`$WORK/analysis/endpoint-balance.json`. To repeat it on an extracted
stream, run `JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m modax_pe.endpoint_balance balance.json "$WORK/out/stream"`.

The [CPU test](test_live_rotation.py) uses a Gaussian multiplied by
one third on the positive half-line. Its force omits the step. The
positive probability is exactly 1/4. An independent Gaussian draw
then has mean acceptance 3/4 and the corrected first-coordinate
mean is $-\sqrt{2/\pi}/2$. The test also checks the retained column
cache, the absolute determinant and reversal after a nontrivial
frame transformation.
