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
