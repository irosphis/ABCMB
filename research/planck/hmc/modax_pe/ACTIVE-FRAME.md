# Freeze an active HMC metric after a discarded prefix

[Coordinate map](active_frame.py) · [Orbit](pilot_kicks.py) · [Counterfactual replay](frame_replay.py)
· [Full trajectory check](replay_direct.py) · [Run guide](RUN.md)

## Why change the proposal?

In the [32-chain Planck run](BATCHED-CHAINS.md), the cold matter density
limited both joint bulk and tail ESS. Let $X,Y,Z$ be one coordinate before
the HMC step, at its proposed endpoint and after the decision. Use the
mean and standard deviation of $X$ from the retained part to standardize all
three. The foreground step leaves the nine active coordinates unchanged.
With acceptance probability $a$ and decision $A$,

$$
 X Z = X Y + X(1-a)(X-Y) + X(A-a)(Y-X).
$$

For the 9,216 post-discard proposals the mean product for cold matter
was 0.435. Its three contributions were 0.161 from the proposal, 0.267
from expected rejection and 0.008 from the realized decision noise
(rounded). A quarter turn would give zero correlation for a matched
standard Gaussian. The original metric came from a small independent
pilot and a curvature limit. The covariance eigenvalues in the nine
active coordinates of the measured population ranged from 0.79 to 1.44.

## One change of coordinates

Use only the first 64 of the 96 discarded rounds, including repeats.
The per-chain offset $o_c$ puts all chains in the same pilot coordinates.
Fit the empirical mean $m$ and lower triangular Cholesky factor $B$ of
the covariance of $z_c-o_c$ in the nine active variables. Freeze both
before the remaining 32 discarded rounds. Subsequent transitions never
update them. The physical map, prior, original shift, cached spectra,
foreground coordinates and recorded states stay in the old basis.

For each chain use $u=B^{-1}(z-o_c-m)$ and $r(u)=B^T g(z)+u$ for a
deterministic proposal force $g$. With $c=\cos t$ and $s=\sin t$,

$$
 v=p+\tfrac t2 r(u),\quad u'=cu+sv,\quad
 z'=o_c+m+Bu',\quad p'=cv-su+\tfrac t2 r(u').
$$

Use fresh unit normal momenta. Both kicks have determinant one. The
rotation has determinant one and the two affine position maps have
reciprocal constant determinants. A momentum flip conjugates the symmetric
step to its inverse. The Metropolis decision uses the original transformed
log posterior at $z,z'$ with the kinetic difference in these standard
momenta. The fixed change of coordinates adds no variable Jacobian. This
argument holds for every frozen frame. Warmup draws are excluded from
posterior statistics. Sharing a fit across warmup chains can leave a
common initialization effect. Diagnostic errors reflect one population.

The frame is a dynamic argument to the compiled two-group scan. Identity
and fitted matrices share one signature. No extra theory call is needed.
The first block after a fit starts from a drained queue. Restart verifies
the prefix and reconstructs the frame from the same blocks. The CPU replay
reconstructs drifts using $BB^T$ and solves for the velocities independently.
The tests include a nonconservative force, a correlated Gaussian with
a discontinuous factor of three, both foreground rules and a restart
after the frame was frozen.

## Forecast from stored endpoints

At fixed $z$ the map from momentum to the proposed position is affine.
With the same frozen inactive coordinates the proposal density is

$$
 \log q_B(z'|z)=-\tfrac12\left\|(u'-cu)/s-\tfrac t2 r(u)\right\|^2
 -9\log|s|-\log|\det B|+\mathrm{const}.
$$

For an endpoint drawn from the original $q_I$, multiply a squared
jump by

$$
 \frac{\min\left(q_B(z'|z), \frac{\pi(z')}{\pi(z)} q_B(z|z')\right)}
      {q_I(z'|z)} .
$$

This integrates the changed proposal and acceptance probability
conditionally at the original starting states. The score includes
unmodified SimAll and all sampling Jacobians. There is no weight
clipping or self-normalization. We never regenerate a retained state
from this calculation.

| Endpoint | Mean weight | Relative weight ESS | Expected acceptance, original to fitted | Cold matter squared jump | Hubble squared jump | Optical depth squared jump |
|---|---:|---:|---:|---:|---:|---:|
| [Shared SSS quintic](frame-offset.json) | 1.008 | 0.482 | 0.781 to 0.829 | 1.139 to 1.774 | 1.126 to 1.773 | 1.822 to 1.619 |
| [Moving FP64 quintic](frame-primary.json) | 1.005 | 0.477 | 0.780 to 0.824 | 1.137 to 1.761 | 1.125 to 1.789 | 1.813 to 1.635 |

Each jump uses the original coordinate variance as its unit. Optical
depth and primordial amplitude lose motion. The two runs share random
numbers. The largest unnormalized proposal weights were 40.1 and 32.0.
These are exploratory one-step estimates. They cannot give the new
chain's mixing rate or Monte Carlo error. Replay each original stream
with `python -m modax_pe.frame_replay out/stream forecast.json --rounds 64`.

To run the new kernel add `--warm-frame 64` to the batched lensing
command with 48 blocks of eight rounds. Use `--pipeline-rounds apply`
and leave previews between checkpoints disabled. The frame applies
only to the endpoint-kick proposal. Every new endpoint still receives
a full physical ABCMB solve with the selected precision and a separate
foreground transition.
