# Conditional foreground moves inside physical HMC

[Original Plik proposal](../FOREGROUND.md) · [Transition](conditional_step.py) ·
[Replay](conditional_replay.py) · [Analytic scan test](test_conditional_step.py)

## Why refresh the foreground amplitudes?

The first 64 rounds of the 16-chain physical run at
[76323b3](https://github.com/irosphis/ABCMB/tree/76323b3a56f082219bf77c38cf83ac73d5404693)
accepted 926 of 1,024 Hamiltonian proposals. Removing the first quarter,
the largest lag-one correlation among the cosmological parameters was
0.54. Among the nuisance parameters it reached 0.84. The split rank
diagnostic reached 1.41 for the thermal SZ amplitude and the SZ-CIB
coefficient. Those early draws motivated the change. They cannot
establish convergence or final credible intervals.

## Factor the work by physical dependence

Let $s$ be the six cosmological inputs and three calibrations, $a$
the 18 other foreground amplitudes and $C$ the current lensed sky.
Run one physical Hamiltonian move, including its full FP64 endpoint
test. Carry the **accepted** sky on each chain. In particular, if an
endpoint is rejected the next step uses the previous sky. The interior
force spectra have no role in this cache.

The [existing foreground kernel](../foreground.py) proposes $a'$ from
a truncated Gaussian in the coordinates obtained by replacing the
cross-correlation coefficient with
$u_\xi=\xi\sqrt{A_{\rm SZ}A_{\rm CIB}}$.
It conditions on $s$ and $C$. Its precision includes the foreground
prior terms. The proposal correction uses the full density of the
candidate. The sampler evaluates the unmodified Plik, Commander and
SimAll likelihoods and the joint prior on the same $C$.

$$
\log r = \log p(s,a'\mid d)-\log p(s,a\mid d)
   + \log q(a\mid s,C)-\log q(a'\mid s,C).
$$

In exact arithmetic the Gaussian terms cancel for these templates.
The remaining ratio is
$\frac12\log[(A_{\rm SZ}A_{\rm CIB})_{\rm old}/
(A_{\rm SZ}A_{\rm CIB})_{\rm proposed}]$.
This identity is an independent check of the implemented ratio. The
actual update uses all four terms above. The probability of generating
no admissible candidate depends on $s,C$ only and adds a self-transition.
No cosmology changes during this update. The two consecutive transition
kernels each preserve the same joint distribution, so their composition
preserves it. Reversibility is checked for the raw HMC orbit separately.

Use a lower triangular factor $L$ of the original fixed covariance in
transformed coordinates $q=z L^T+q_0$. Keeping the first nine entries
of $z$ fixes the first nine physical variables exactly. A triangular
solve updates only the remaining entries, including each chain's
individual shift $q_0$. The conditional density is evaluated in physical
amplitude coordinates. The next HMC state restores the log Jacobian of
the sampling coordinates once. The split integrator computes its first
force afresh after a half rotation.

## Storage and verification

Use `--foreground 512` with `--split` to enable the additional
transition. The default count zero leaves the original transition intact.
The same compiled scan handles all decisions. A separate random stream
is indexed by transition and chain. Checkpoints include the retained
FP64 spectrum and iteration counter. No conditional transition is applied
to the independent reverse-orbit launches. The stored chain includes
HMC rejections even when their subsequent foreground draws move.

Each saved first-orbit sky table ends with one conditional candidate
per chain. The CPU replay checks the source of that spectrum including
rejections, the conditional density identity, the fixed coordinates,
the transformed candidate, all accept keys and the retained sample.
The replay test interrupts a run and checks the complete regenerated
block and checkpoint for exact equality. Altering a recorded decision
must fail the audit.

For an independent fixed-sky test, run the following with the CPU
JAX environment and an existing physical stream directory.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.check_conditional \
    "$DATA" out/stream conditional.json
```

The [fixed-sky test](conditional-host.json) keeps the 16 actual initial
spectra from the physical run. To detect use of the wrong sky it places
NaNs on the unused branch, alternately modeling HMC acceptance and
rejection. There are 64 conditional iterations per sky. This test
generates no new cosmological draws.

## Retaining the starting derivative for full FP64 Verlet

A direct velocity Verlet step starts by applying the force stored with
the current position. Changing any foreground amplitude invalidates
that force even though the physical sky has not changed. Let
$C(\theta)$ be the lensed spectrum and $D=\partial C/\partial\theta$
the six spectral columns. For fixed cosmology and new amplitudes $a'$,

$$
g_\theta' = \partial_\theta \log p(\theta,a',C)
              + D^T \partial_C \log p(\theta,a',C).
$$

The direct sampler keeps the final columns of each orbit alongside
its sky. On HMC rejection it retains the previous pair. A conditional
move recomputes the score derivatives, contracts with those columns,
and applies the full sampling-coordinate pullback, including the log
Jacobian and the optional lowE secant in the force. The force after
a rejected conditional candidate is unchanged. The likelihood in
the acceptance test always includes the original table.

This route requires `--column-pullback --foreground 512` and FP64.
The drift scan overwrites the last-column buffer. The sampling scan
carries only one retained column tensor, never a derivative history
over iterations. For eight chains, six columns, four spectra, 2,509
entries and eight bytes per value, the extra retained tensor occupies
3,853,824 bytes. It is also saved in the checkpoint so a restart can
reuse the exact same columns.

The analytic scan test compares every force after refresh with the
gradient of an independent nonlinear test objective. It exercises both
HMC and conditional rejections, checkpoint recovery, and the raw
reverse orbit. The [physical cache check](check_force_cache.py)
reuses the first eight actual FP64 skies and directional columns from
the [matched comparison](MATCHED.md). The ordinary modax forward
wrapper and the explicit cached pullback receive the same full Planck
score at each changed amplitude. The test inserts NaNs into the unused
sky and derivative branch. It checks all selected tensors, scores and
fixed coordinates. These are fixed-cosmology tests of the derivative
cache.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.check_force_cache \
    "$DATA" matched/out/forcesdouble out/stream/metric.npz force-cache.json
```

For the [eight-sky check](force-cache-host.json), 227 of 256
conditional attempts moved. One empty candidate batch correctly stayed
put. The largest relative norm discrepancy of the 27-coordinate force
was 2.15e-14 or less. The maximum absolute log-density discrepancy
was 3.87e-12 or less. These measurements compare two contractions of
the same FP64 physical derivatives. They do not measure the error of
those derivatives against a separate Boltzmann solver.

## Measure motion in the two transitions

[The motion summary](move_stats.py) reconstructs the point after the
HMC accept/reject test from the previous state and the raw endpoint.
It then compares that intermediate point to the retained point after
the foreground update. Write $a$ and $b$ for the two physical jumps,
each divided by the retained marginal standard deviation. The output
`moves.json` reports the means of $a^2$, $b^2$, $2ab$ and $(a+b)^2$.
The cross term matters when the second transition cancels part of
the first. All averages include self-transitions. The width column
compares row norms of the actual transformed-coordinate factor and
its pilot factor. This ratio is invariant to a right orthogonal rotation
such as replacing the original square root with a Cholesky factor.
Use ESS and rank diagnostics to assess long-range mixing.

## Separate the invariants of a conditional draw

[The first T4 run](https://drive.google.com/file/d/13jsc0fePzbrShBW2YlD8HqcR1SySWBp6/view)
at [7938ff2](https://github.com/irosphis/ABCMB/tree/7938ff2bc1c95233a6e4e7efb29f7b58807c74b6)
completed the endpoint and force comparisons. The foreground guard
stopped the scan when saving the first block. No draws from this run
are used. Its single failure flag does not identify which check failed.
A CPU replay with the previous 32 blocks' first physical endpoints
and this run's triangular metric passed all 512 conditional proposals.
The maximum absolute difference from the conditional density identity
was below 1.48e-11 and that of the low-multipole scores below 8.53e-14.

The update now checks *both* the physical proposal being scored and
the whitened position for exact equality of all nine fixed entries.
The corresponding upper-right block of the metric must be exactly
zero. Decoding the new position a second time involves another matrix
product and a nonlinear transform. Only this reconstruction check
allows a fixed-entry error up to 32 FP64 epsilons times one plus the
absolute input. A change to the actual proposal fails even at one ULP.
The bounds on the full reconstruction (1e-10) and on Commander and
SimAll (1e-8) are unchanged. A failure still stops sampling. The block
records contain separate reason bits, absolute and scaled residuals
and the count of non-identical reconstructed fixed rows. The CPU
replay independently checks positions, physical rows and decisions.
