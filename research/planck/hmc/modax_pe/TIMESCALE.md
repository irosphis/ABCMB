# One cosmological solve for several nuisance kicks

[Integrator](timescale.py) · [Chain pipeline](kick_groups.py) · [Replay](replay_direct.py) ·
[Analytic check](check_timescale.py) · [Measured moments](nested-host.json)

## Split by what changes the CMB

For the Planck configuration here, only the first six parameters
enter the theory solver. The three calibrations and 18 foreground
coordinates change the likelihood. They can also change its derivative
with respect to the sky. Holding the forces fixed during a nuisance
trajectory would ignore that dependence.

Use the lower triangular factor of the same frozen covariance as in
the [conditional move](CONDITIONAL.md). In the whitened variables
$z=(s,f)$, the cosmological inputs $x_s$ depend only on $s$.
The nuisance parameters can depend on both. Write $x=D(Lz+b)$,
where $D$ includes the optical-depth and amplitude shear. At fixed $s$
compute the physical $C(x_s)$ and all six columns $J=\partial C/\partial x_s$
once. At each new $f$, evaluate

$$
 g(z) = (\partial_z x)^T
 \left[\partial_x \ell(x,C) + (J^T\partial_C \ell(x,C),0)\right]
 +\partial_z \log |\det(\partial_z x)|.
$$

The gradient of the spectral score, the direct parameter term, and the
coordinate pullback are recomputed at **every** kick. The actual code
uses the configured interior force, including the optionally rounded
probe and one-bin SimAll secant. The six derivative columns live only
inside one chain group at one slow midpoint. Neither the ODE trajectory
nor the derivative cache goes into the sampler history.

## Symmetric splitting

Let $R_s$ and $R_f$ rotate the corresponding positions and momenta
about the frozen origin $a$ as in [split HMC](SPLIT.md). Let
$K_\delta$ add $\delta(g(z)+z-a)$ to **all** momenta. One outer step
of length $h$ and $m$ inner kicks, with $\delta=h/m$, is

$$
 R_s(h/2)\left[R_f(\delta/2)\ K_\delta\
 R_f(\delta/2)\right]^m R_s(h/2).
$$

The two rotations commute. The implementation combines adjacent fast
half-rotations inside each bracketed sequence. A kick is a translation
in momenta at a fixed position. Each such translation preserves volume
even for a discontinuous deterministic force, by integration over
momenta at each position. Both rotations have determinant one.
Momentum reversal inverts each piece and the sequence is palindromic.
The usual kinetic correction and the complete FP64 endpoint energies
therefore apply in exact arithmetic. Numerical reversibility still
requires testing with **new** physical evaluations. The subsequent
conditional foreground transition is separate.

For $m=1$ the existing integrator path is unchanged. For $m>1$ the
ordered host queue sees one job per **outer** step and chain group.
The data writer and independent CPU replay see every inner force in
chronological order. The latter checks that all slow coordinates and
physical cosmologies are fixed within a group of kicks and that the
archived first-orbit skies are identical. Every chain still gets an
independent MH decision with the original lowE table.

## What the small tests establish

The [compiled tests](test_timescale.py) compare one and two outer steps
with four and three substeps, respectively. A separate differentiated
model recomputes the spectrum at each substep. The tests compare all
forces, components, spectra, forward and reverse states, host call
counts and acceptance probabilities. A differentiable example checks
the determinant explicitly. Mixing a fast coordinate into cosmology
through a deliberately invalid metric fails the finite-state test.

In the 27-coordinate analytic target set $A=z_0$ and
$B=z_6-0.35z_0$. The density is standard normal in $A,B$ and every
other independent coordinate, multiplied by
$\exp(-1.2\,\mathbf 1_{AB>0})$. Thus

$$
 P(AB>0) = (1+\exp(1.2))^{-1},\quad
 E[AB] = -\frac{2}{\pi}\tanh(0.6).
$$

The integrator deliberately uses $A+0.16$ inside the proposal and
omits the discontinuous derivative. It uses $A$ and the sign penalty
for acceptance. On CPU with 16 chains, 256 discarded transitions and
4,096 retained per chain, the measured same-sign frequency was
$0.23567\pm0.00261$ (exact 0.23148). The product mean was
$-0.34068\pm0.00644$ (exact −0.34190). Errors are standard errors of
the 16 independent chain means. 46,624 of the 65,536 retained moves
were accepted. These are analytic tests, not Planck results.

## Run

Run from the [physical split environment](SPLIT.md). Keep trajectory
length $1.16$ for three schedules: two slow steps with one kick each,
one slow step with four kicks, and one slow step with one kick.
Only the latter two have the same number of physical solves. Measure
rejection, movement, effective draws per second and numerical closure
before choosing a production schedule.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.check_timescale nested-host.json

bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" stream "$WORK/positions.npz" \
    --split --selected-saves --chains 16 --block 8 --blocks 64 \
    --steps 1 --dt 1.16 --inner-steps 4 --seed 621487 --wave-tiles 1 \
    --projection shared --width 2 --groups 0 --host-workers 2 \
    --lowe-secant --early-system --late-tau --force-cells 4 --saha-panels \
    --radial-families 2 --bounded-sky --limber-blocks --angular-response \
    --endpoint-sky packed --chain-groups 4 --modax-endpoint --merge-saves \
    --join-values --foreground 512 --grid-kicks --prefetch --interleave \
    --wave-precision float32 --reduce-waves
```

## Compare the schedules after sampling

Run the independent stream analysis first. For this command each
folder contains `out/stream` and `analysis`. The reference JSON supplies
one fixed marginal standard deviation per cosmological variable.

```bash
python -m modax_pe.compare_schedules class.json schedules.json \
    two=run-two nested=run-nested one=run-one
```

Let $D_c$ be the mean of the squared jumps on chain $c$ after dividing
each coordinate by its common reference SD. Average over the six
cosmological parameters and all adjacent retained draws, including
rejections. A round advances every chain once. The statistic
$\sum_c D_c/t_{\rm round}$ therefore measures displacement per second.
It is sensitive to short-range mixing. It does not replace bulk and
tail ESS, which depend on longer-range correlations.

The interval uses 10,000 resamples of entire chains in each independent
run. It holds the measured times and reference SDs fixed. The timing
is the median synchronized block duration per round after the first
block. The separate ESS rates include compilation and rejected draws,
with an additional clock through the end of the reverse calculation.
Report cold and warm costs separately.

## Bound the pilot as well as the orbit

The [first T4 launch](https://drive.google.com/file/d/1I7kLLxd16xjrE13wu6cF2EJKn1UMMSjS/view)
of the four-substep command reached the initial physical columns and
the FP64 endpoint. It failed before the first orbit. The stand-alone
force used the general independent-row derivative transformation on a
function that already returned all six columns. With the grouped
contraction disabled, XLA requested 15,325,714,368 temporary bytes for
this force. A T4 could not serve that allocation. In the previous
two-step run the same input and output sizes with a local contraction
used 2,508,261,736 temporary bytes. These are compiler memory estimates,
separate from sampled board memory. No draws came from that failed job.

Joined forward-column runs now always contract the standalone score
**within** each group. During the actual nested trajectory, a group
keeps the columns and applies each new nuisance score to them before
leaving that group. No full derivative history is propagated between
groups. The pilot, which does not integrate a trajectory, still
checks the local force against all six numerical columns computed
before metric estimation. This check also covers the SimAll proposal
term when enabled.

## Metric identity across devices

By default the comparison requires identical Cholesky factors and
origins. Separate T4 allocations reproduced the parameter bank, initial
positions, pilot mean, pilot covariance factor, scale and shift exactly.
They did not reproduce the curvature adjustment bit for bit. Between
the two-step run and the failed preflight above, the relative operator
norm of the factor difference was 7.59e-7 and the largest change of a
whitened origin was 3.44e-6. The former is the spectral norm of
$L_0^{-1}(L_1-L_0)$, which bounds the change when mapping a unit
vector and undoing the first map.

For a comparison at matched nominal settings across allocations, pass
`--metric-tolerance 1e-5` explicitly. This permits differences of at
most that size in **both** quantities. The program still verifies both
digests against the original run, the common pilot inputs, the
transformed center identity and the shared physical settings. It
reports the measured deviations with the performance ratios. Do not
label such a comparison bit-identical. An intentional change of
solver or trajectory length requires a separate comparison.
