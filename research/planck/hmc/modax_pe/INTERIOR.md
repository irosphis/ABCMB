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
