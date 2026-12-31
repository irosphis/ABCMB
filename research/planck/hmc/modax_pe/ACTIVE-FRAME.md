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

## Physical result on the T4

The [two 32-chain runs](PLANCK-CHAINS.md) used the same numerical
target, random keys, momenta, metric at initialization, positions,
pilot bank and reference grid. Each attempted 12,288 full physical
transitions. Their first 64 rounds produced slightly different frames.
The [prefix audit](frame-transfer.json) finds an initial maximum absolute
change of 0.000198 in TT $D_\ell$ (microkelvin squared) and 0.000116
in Plik log likelihood. Initial SimAll scores agree. The first
foreground decision difference occurred at round 5 and the first
main difference at round 16. There were nine foreground and 35 main
decision changes out of 2,048 in the prefix. The difference predates
activation of the new metric. The responsible floating point kernel
has not been uniquely identified.

A [paired replay of the foreground choices](prefix-choices.json)
regenerated the candidate normals for these 64 rounds from the same
keys in both runs. It checked the proposal weights, support counts
and selected slots against the recorded transitions. Counting chains
and rounds from one and candidate slots from zero, chain 25 already
had 16 versus 17 supported candidates on round 1, with slot 235
selected in both. On round 4, chain 15 had 21 versus 22 supported
candidates. The selected slot switched from 215 to 222 and that chain
had its first foreground acceptance disagreement in round 5. Across
the prefix the counts differed 445 times and the selected slots
differed 327 times. Hard support and discrete selection can turn a
small initial perturbation into a different trajectory even when
both transitions accept. Equal random keys alone do not impose a
common warmup sample.

The [forecast](frame-combined.json) predicted a mean acceptance
probability of 0.8193 from the fixed-metric trajectory. Repeating the
calculation at those same endpoints with the second run's actual
frozen fit gave 0.8166. The [observed probability](frame-result.json)
was 0.8197, up from 0.7804. The observed probability change was
0.0392 with a paired standard error of 0.0041 across 32 chain means.

The first pair of columns reports the mean product of consecutive
standardized states. The next four give expected squared jump distances
in units of the original variance. The final column is the standard
error of the paired change from original to fitted. The forecast and
transfer apply one-step reweighting at identical endpoint values.
The observed columns use the actual acceptance probabilities from the
two trajectories. Synchronized random inputs do not imply equal states.

| Parameter | Lag before | Lag after | Jump before | Forecast | Transfer | Jump after | SE of change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baryon density | 0.395 | 0.115 | 1.223 | 1.798 | 1.783 | 1.714 | 0.022 |
| Cold matter density | 0.437 | 0.151 | 1.139 | 1.758 | 1.722 | 1.648 | 0.017 |
| H0 in km/s/Mpc | 0.442 | 0.148 | 1.123 | 1.756 | 1.725 | 1.648 | 0.020 |
| Optical depth | 0.102 | 0.200 | 1.806 | 1.569 | 1.570 | 1.607 | 0.029 |
| Log amplitude | 0.101 | 0.202 | 1.817 | 1.572 | 1.557 | 1.598 | 0.026 |
| Scalar index | 0.409 | 0.182 | 1.198 | 1.638 | 1.606 | 1.577 | 0.021 |

The slowest joint bulk coordinate changed from h to the 100 GHz
temperature calibration, and the slowest tail changed from cold
matter to optical depth. The lag decomposition and ESS measure
different properties. The [standalone report](frame_result.py)
computes motion from the saved proposals and decisions. The
[aggregate analysis](physical_summary.py) recomputes mixing with
the entire retained population. Its minimum ESS rates charge all
discarded transitions and external compiler costs.

~~~bash
python -m modax_pe.frame_replay "$COMBINED/out/stream" frame-combined.json --rounds 64
python -m modax_pe.frame_replay "$COMBINED/out/stream" frame-transfer.json \
    --rounds 64 --fit-stream "$FITTED/out/stream"
python -m modax_pe.frame_result "$ARCHIVE" frame-result.json
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu MODAX_TARGET=cpu \
  python -m modax_pe.prefix_choices "$COMBINED/out/stream" "$FITTED/out/stream" \
    "$DATA/baseline" prefix-choices.json
~~~
