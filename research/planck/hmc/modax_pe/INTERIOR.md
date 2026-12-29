# Direct HMC with a cheaper force between exact endpoints

The first [T4 trajectories](SCANS.md) had two limitations. Each proposal
needed three fresh FP64 joint evaluations. The change in the SimAll
log likelihood was much larger than the smooth integration residual.
The following experiment isolates the costs and effects of addressing
each issue. The default [direct sampler](DIRECT.md) is unchanged.

## Three matched trajectories

Use the same two starting rows, transformation, CUDA metric, momenta,
decision keys and priors in all three arms. Take 48 transitions per
chain in blocks of four, with three drifts of size 0.2. Keep the raw
Plik TTTEEE, Commander TT and SimAll EE likelihood throughout. All
endpoints use the cooperative FP64 CUDA solver with aligned events
and the full FP64 lensed projector. Reconstruction is off.

| Output | Force at the endpoints | Force at the two internal positions |
|---|---|---|
| scansmooth | Smooth terms only | Same as endpoint |
| scanguide | Smooth terms plus the SimAll secant | Same as endpoint |
| scanmixed | Same as scanguide | modax and Enzyme with the same secant |

[interior.py](interior.py) reuses the initial ABCMB model and radial
table. It evaluates the same four physical perturbation directions
using the compact reader, the 0.03 ceiling, one direction per thread
and the reduced late equations. The interior projector uses FP32 local
radial samples, full radial support and a 0.125 angular correction
fraction in FP32. The ODE options are `double`, `factors` (only the LU
factors use FP32) and `single` (FP32 ODE and factors with the
[rearranged quotients](PRECISION.md)). The outer HMC state, throughout
the orbit, uses FP64. The target always uses the full endpoint settings.

## SimAll in a proposal

For multipole $\ell$, let $T_{\ell,j}$ be the SimAll log probability
in bin $j$ and $b_\ell$ the table's spectrum conversion factor in bins.
The calibrated coordinate and proposal slope are

$$
u_\ell = b_\ell C_\ell^{EE}/A_{\rm Planck}^2,\qquad
j = \lfloor u_\ell \rfloor,\qquad
s_\ell = \tfrac12 (T_{\ell,j+1}-T_{\ell,j-1}).
$$

The [proposal](../lowe_force.py) clamps the neighboring bin indices to
the available range. Its extra covector has spectral components
$s_\ell b_\ell/A_{\rm Planck}^2$ and calibration component
$-2\sum_\ell s_\ell u_\ell/A_{\rm Planck}$. We propagate both through
the spectrum and coordinate transformations. The log score still uses
the bin value supplied by clipy. The secant is a proposal choice and
does not represent the derivative of the table. The smooth reference
excludes this term from the force only. Neither the metric nor the
acceptance function has a secant correction.

## Why the correction works

Write $K_F(t)(q,p)=(q,p+tF(q))$ and $D(t)(q,p)=(q+tp,p)$. Both
are invertible shears. For a deterministic position-only force the
kick is a translation on each fixed-$q$ momentum slice. It preserves
volume even for a discontinuous table. With $h$ the step and $E,I$
the endpoint and interior forces, the three-drift map in execution
order is

$$
K_E(h/2),\ D(h),\ K_I(h),\ D(h),\ K_I(h),\ D(h),\ K_E(h/2).
$$

Momentum reversal conjugates each shear to its inverse. The sequence is
palindromic, so reversing momentum at the end gives a volume-preserving
involution in exact arithmetic. Accept with the full ratio

$$
\min\!\left(1,\exp\left[L(q')-L(q)+
(\lVert p\rVert^2-\lVert p'\rVert^2)/2\right]\right)
$$

where $L$ contains all three endpoint log likelihoods, priors and the
log Jacobian. Internal values do not enter this ratio. Refresh momenta
independently each round and keep the retained endpoint force on
rejection. No adaptation of the force policy within a trajectory is
permitted by this argument. Numerical reversibility must still be tested.

## Matched T4 results

[Measurements](interior-t4.json) · [Numeric archive](https://drive.google.com/file/d/1kYO1AKc-NBRXQX6UOe9fxsC9LQowlJEY/view)

These three runs used revision `87770e06f14a2c5d0b8354087e209d1bcfd32e3c`
on the same Tesla T4 allocation. Each round advances both chains. The
warm time is the median of the last eleven synchronized four-round
blocks divided by four. Jump distance is the mean squared displacement
of a single chain in the fixed whitened coordinates, including zeros
on rejection.

| Arm | Accepted | Mean acceptance probability | Jump | Seconds per round | Jump per chain per second | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 70/96 | 0.7707 | 6.573 | 19.724 | 0.333 | 8,655 |
| Guided | 94/96 | 0.9834 | 8.992 | 19.655 | 0.457 | 8,653 |
| Mixed | 94/96 | 0.9847 | 9.032 | 11.298 | 0.799 | 9,459 |

Adding the secant changed 26 decisions relative to smooth proposals.
The mixed and guided decisions differed on two common keys despite
equal totals. Removing the table **from the acceptance calculation**
in a counterfactual replay would have changed 25, 13 and 14 decisions
respectively. All actual decisions included the original table.

The warm joint forces for two positions took 6.357 s at the mixed arm's
FP64 endpoint and 2.661 s at an internal point. Replacing two of the
three forces gave a **1.74-fold warm trajectory speedup** over guided
FP64. A single gradient benchmark would overstate the gain.

| Arm | Scan lowering + compilation, s | Timed blocks, s | Process through last block, s | Reverse diagnostic, s |
| --- | ---: | ---: | ---: | ---: |
| Smooth | 74.41 | 941.34 | 1,627.20 | 78.85 |
| Guided | 74.07 | 940.51 | 1,520.70 | 78.10 |
| Mixed | 192.94 | 543.95 | 1,845.11 | 45.05 |

Process times include setup, initial solves and additional compilation.
They exclude allocation, installation and subsequent diagnostics.
The mixed arm separately spent 73.34 s setting up the internal solver
and 547.0 s lowering and compiling its standalone force. The mixed
48-round run cost 324 s more overall. Dividing the 721 s additional
non-block time by the warm saving predicts crossover near round 87.
This estimate depends on compilation caches and run order.

### Numerical checks

* Replaying all 96 mixed proposals with standalone FP64 forces took
  part of a 461.33 s audit. The maximum absolute difference in endpoint
  log likelihood was $1.02\times10^{-10}$ or less. The maximum relative
  error in the whitened force was $3.63\times10^{-12}$. The 48 sampled
  internal points had larger differences, up to 0.0661 in log likelihood
  and 1.70% in force, with 0.81% RMS force error. The lowE score did not
  change on those 144 comparisons.
* The eight reverse paths per arm include rejected proposals. Maximum
  position errors were $2.71\times10^{-8}$, $8.88\times10^{-16}$ and
  $4.44\times10^{-16}$ respectively. No returned lowE score differed
  by more than $10^{-9}$. For the mixed arm the maximum absolute
  forward plus reverse log ratio was $4.55\times10^{-13}$.
* A direct neighboring-bin calculation at the two common inputs
  reproduced the additional standardized force within $2.10\times10^{-12}$.
  An independent CPU process replayed 950 saved spectra and nuisance
  inputs through Cobaya. All four components agreed within
  $4.78\times10^{-12}$. Both implementations use clipy. This tests
  units, calibration, ordering and score assembly, without independently
  testing the likelihood library.
* The archive SHA-256 is
  `34c9ec1025aa4e40db1d0d7cf6f0cbd00a277aeeefd2d12d8d20c2c651ded19f`.
  It contains the synchronized timings, telemetry and numerical records.
  The Planck likelihood files require their own installation.

## Run and inspect

Use the checkout, environment, data and board telemetry in [DIRECT.md](DIRECT.md).
In a fresh directory set `precision` to one of the three options above.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" interior "$precision"
cp gpu_samples.csv out/
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.compare_interior out comparison.json
```

In the separate CPU reference environment run

```bash
CLIPY_NOJAX=1 python "$HMC/reference/verify_saved.py" "$DATA" cobaya.json \
    out/scan*/{baseline,initial,block_*,reverse}.npz out/scanmixed/interior.npz
```

The [comparison](compare_interior.py) requires matching input settings,
metric digests, fresh momenta and keys, then reconstructs every forward
decision from the saved forces. The checkpoint and production timer
precede both additional audits.

* [roundtrip.py](roundtrip.py) calls the same compiled block with all
  eight raw endpoints of the last block and negated momenta. This
  includes rejected proposals. Each reverse drift solves the model
  again. Compare the entire orbit, final momenta, score components
  and the sum of the two log ratios. The diagnostic carry is discarded.
* [interior.py](interior.py) separately recomputes all 96 proposed
  endpoints of the mixed arm and the 48 internal points of the first
  orbit in each block using the FP64 CUDA reference. Check forces
  after transformation and report changed lowE scores separately.

These short, matched runs are for costs, numerical behavior and
proposal diagnostics. A difference in accepted counts on common keys
alone does not establish a gain in posterior efficiency.
