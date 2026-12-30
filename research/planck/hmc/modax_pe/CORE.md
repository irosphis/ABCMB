# Moving the nine cosmological and calibration coordinates by HMC

[Orbit](kick_groups.py) · [Conditional transition](CONDITIONAL.md) ·
[Analytic example](check_timescale.py) · [CPU results](split-nine.json) ·
[Work accounting](split_work.py) · [Baseline](PHYSICAL-HMC.md)

## Motivation from physical trajectories

The Gaussian flow already integrates the linear force from the frozen
pilot exactly. The residual score is $r=g(z)+z-m$, where $m$ is the
whitened pilot center. For the two-step baseline, consider all 12,288
interior evaluations in the last 384 rounds of 16 chains, including
rejected trajectories. Group the coordinates **after** the full score
has been mapped to the lower triangular basis.

| Coordinates | Mean squared norm of residual | Fraction of total | RMS oscillator work |
| --- | ---: | ---: | ---: |
| Six cosmological | 0.48937 | 2.56% | 0.70884 |
| Three calibration | 0.26939 | 1.41% | 0.52286 |
| Eighteen foreground | 18.34727 | 96.03% | 4.53935 |

For coordinate group $B$ define

$$
 W_B = \tfrac12 \Delta(\|p_B\|^2+\|z_B-m_B\|^2).
$$

Rotations leave this quantity unchanged, so the net work comes from
the kicks. The change starts **after** any preceding conditional update
and ends **before** the next conditional update, whether the proposal is
accepted or rejected. With $\ell$ the full transformed log posterior,

$$
 \log r_{\mathrm{MH}} =
 \Delta(\ell+\tfrac12\|z-m\|^2) - \sum_B W_B.
$$

Reassembling the 6,144 log ratios from the baseline reproduces them
to within $6.43\times10^{-13}$. The force share does not give a
fraction of the rejections. Terms on the right can cancel.

## Move complementary blocks

Write the map to the transformed model coordinates as

$$
 q=\begin{pmatrix} A&0\\ B&D\end{pmatrix}
 \begin{pmatrix}u\\v\end{pmatrix}+q_0,\qquad
 u\in\mathbb{R}^9,\quad v\in\mathbb{R}^{18}.
$$

For the HMC orbit keep $v$ and its momentum fixed. Only $u$ and its
momentum rotate and receive the kick. The physical foreground amplitudes
still change through $B$. The active score contains both
$A^T\partial_{q_1}\ell$ and $B^T\partial_{q_2}\ell$. Dropping the
foreground gradient before the pullback would discard the second term.

Each kick is a translation in the nine momenta. The combined
half-rotation, kick and half-rotation is volume preserving and
reversible under momentum reversal, also for a deterministic
approximate force. The inactive kinetic terms cancel. The decision
retains the full original FP64 target with the SimAll table. This
transition alone is reducible. It must be composed with the
[conditional foreground MH transition](CONDITIONAL.md), which
changes $v$ with $u$ fixed. Both kernels preserve the same joint
distribution. The composition need not be reversible.

The separate option uses one kick per physical midpoint. Multiple
outer steps remain possible. The default sampler remains unchanged.
For the single-step experiment we chose an angle of $\pi/2$ before
sampling. In the unit Gaussian limit this replaces the active centered
position by the initial momentum. It gives no guarantee for the
non-Gaussian Planck posterior. Compare efficiency against the other
schedules, accounting for both the block change and the angle change.

## Checks and invocation

The CPU example uses independent standard normal coordinates $a,b$
reweighted by $\exp(-1.2\,\mathbf 1_{ab>0})$. The physical second
variable is $x_9=b+0.35a$ using zero-based indexing and the metric
has $L_{9,0}=0.21$. The example deliberately biases the optical
proposal by $0.16$ and uses an exact conditional draw of $b$.
It exercises the HMC block, the fundamental sign discontinuity and
the composition. The [disk test](test_conditional_step.py) separately
exercises the actual bounded Plik candidate generator, two MH tests,
recovery and a detached replay. The [work tests](test_split_work.py)
check the energy identity and inactive coordinates.

After 256 discarded and 4,096 retained transitions per chain across
16 CPU chains, the sign-agreement frequency was $0.22995\pm0.00193$
(exact $0.23148$). The product mean was $-0.34611\pm0.00417$
(exact $-0.34190$). Errors use the scatter of independent chain means.
HMC accepted 48,363 of 65,536 retained proposals. These are analytic
test values only.

Use the same [solver and data environment](SPLIT.md). In the last
command, supply the output and analysis directories of a completed
split run to recompute the work profile.

~~~bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.check_timescale \
  split-nine.json --separate-foreground

bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" stream "$WORK/positions.npz" \
  --split --selected-saves --stage-storage --source-window --directed \
  --chains 16 --block 8 --blocks 64 --steps 1 --dt 1.5707963267948966 \
  --separate-foreground --seed 970301 --wave-tiles 1 --projection shared \
  --width 2 --groups 0 --host-workers 2 --lowe-secant --early-system --late-tau \
  --force-cells 4 --saha-panels --radial-families 2 --bounded-sky \
  --limber-blocks --angular-response --endpoint-sky packed --chain-groups 4 \
  --modax-endpoint --merge-saves --join-values --foreground 512 \
  --grid-kicks --prefetch --interleave --wave-precision float32 --reduce-waves --passive-tau apply

python -m modax_pe.split_work out/stream analysis
~~~

## Tesla T4 results with one fresh force per proposal

[Six-parameter corner](https://drive.google.com/file/d/13GsCJ6bgSKEJzOe0qqAFt96ua_sYX7Zm/view) · [CLASS comparison](https://drive.google.com/file/d/1Wk8fRfnceh_Y2LH4dzhuNIZ4tYKgmSfK/view) · [Foreground improvement](MULTIPLE-TRY.md)

The physical run at `de48b7e` used the command above. The single
mixed-precision kick was recomputed at the midpoint of every orbit.
The moving-grid FP64 endpoint included lensed TT, TE and EE with full
Plik, Commander and unmodified SimAll, without lensing reconstruction.
Dropping SimAll would have flipped 1,794 HMC decisions. The foreground
step used the first eligible draw from 512 candidates.

| Quantity | Two fresh kicks, 27 active | One fresh kick, 9 active |
| --- | ---: | ---: |
| Minimum bulk ESS | 1,808 | 2,480 |
| Minimum tail ESS | 2,563 | 1,505 |
| Minimum bulk ESS per wall second | 0.195 | 0.421 |
| Minimum tail ESS per wall second | 0.277 | 0.255 |

Both runs used 16 chains for 512 rounds, with 128 discarded. The
throughput gain for the bulk is 2.16 times. Tail efficiency fell
by 7.7%. Thermal SZ limited both diagnostics in the nine-coordinate
run. Trajectory length and update order also changed, so the table
measures the complete transition kernels. The multiple-try experiment
above addresses the remaining foreground bottleneck in a separate
frozen-force sampler.

The new move accepted 6,997 of 8,192 HMC proposals and 7,156 of 8,192
conditional updates. Across 27 parameters the maximum rank split
R-hat was 1.00462. The 6,144 retained draws gave a posterior mean
$H_0=67.294$ and standard deviation $0.616$ km/s/Mpc, with estimated
Monte Carlo error 0.011 on the mean. The last 128 reverse trajectories
had zero SimAll mismatches and maximum log-ratio mismatch 0.00001336.
CPU Cobaya/clipy checked 3,136 saved inputs to within 7.05e-12 per
component. This checks the interface to the shared likelihood code.

Measured sampler wall time was 5,893.75 s. The first eight rounds
took 1,167.32 s including compilation. Warm rounds took 9.3603 s
each. Sampled board peak was 9,459 MiB. The allocator reported
5,351 MiB at peak. Data staging and independent rescoring are
outside this timer.

Owner archives with the installed versions, trajectories and audits

[Part 1 of 4](https://drive.google.com/file/d/1sW3H2Q_EprFgBlbMEa7qXygNk4N6q3tp/view) ·
[Part 2 of 4](https://drive.google.com/file/d/1RnkmDzfDV1zr6lcHKEQxykZYrYB2wpCR/view) ·
[Part 3 of 4](https://drive.google.com/file/d/15L38pxFNRliIqV1fHHGX4Ty01eZl5_Iz/view) ·
[Part 4 of 4](https://drive.google.com/file/d/1id2ZfZ5gbwP1Ds27tQwmllYPf-F456x4/view)
