# Preserve the primary trajectory when adapting sensitivity steps

[Kernel rule](step_limit.py) · [Grouping](groups.py) · [Warp layout](reader.py) ·
[Diagnostic inputs](trial_history.py) · [Numeric results](anchor-host.json)

## The error experiment

The FP64 pair contains two ABCMB cosmologies, 200 modes, 500 source
times and four dynamical derivatives. In the early phase almost all
attempts have a lower bound from the global cap in log scale factor.
The first requested source is near $\ln a=-7.27$ while modes start
between $-17.18$ and $-10$. There is no interior interpolation query
in that prefix.

For an interval starting at $t_0$ put $s$ equal to its first requested
time, clipped to its exit. Use the original adaptive controller with
trial step $h$ and the original dense-output ceiling $H=0.03$. The new
rule is

$$
 h_{\rm use}=\min(h,\max(H,s-t)).
$$

The solver still clips at the exit of each physical interval. A step
longer than $H$ can at most reach $s$. Once the remaining gap is small,
the original cap also protects a step that crosses $s$. No CMB samples
are removed. The trials before the first observation now depend on the
embedded estimator. This changes the discretization.

With this rule on **all** copies the number of early attempts decreases
from 103,895 to 61,756. Across all four phases it goes from 207,993 to
166,055. This version is unsuitable as a general replacement. The
state norm error against the tighter ABCMB R4 control rises to
$2.82\times 10^{-4}$. Twelve high-wave-number modes used for matter
account for 99.91% of its squared error. A per-mode least-squares
amplitude fit diagnoses the shape of the residual. It is never applied
to the prediction.

The absolute TT discrepancy reaches 3.78 $\mu\mathrm{K}^2$ in
$D_\ell$. The two log likelihoods change by +0.106 and −0.118 against
R4. The scaled smooth forces differ by 23.68% and 54.95% from the
capped log-time control. Yet holding the likelihood derivative at the
capped spectra reduces the relative changes to 0.0166% and 0.0556%.
This is the same [separation of spectral and likelihood responses](FORCE-ORIGIN.md)
as the earlier investigation. It suggests keeping accurate values and
using the lower cost calculation only for the transfer derivative.

## One primary and three followers

In the one-direction implementation each cosmology and mode already
have four copies of the primal state. Assign the first copy the original
step controller. It supplies all physical values and the first physical
direction. The other three use the source rule and supply one derivative
each. At every event the four trajectories start from the accurate
primary state again. The sensitivity translation uses that state and
the existing moving-event and moving-observation terms.

The implementation repeats a time slot at entry for the primary and
at the first requested output for each follower. Both paths remove the
extra output immediately. The full-step copies are consecutive in the
launch, avoiding a slow lane in every group of four. An inverse
permutation restores physical order. Copies must agree bitwise within
the three followers, and incomplete or nonfinite trajectories are
invalid. Both sets of accepted, rejected and attempted counts are
retained, so the actual number of attempted trajectory steps is
$N_{\rm primary}+3N_{\rm follower}$.

## What the anchored run recovered

The primary has 207,993 attempts. The three followers each have
166,032. Together this gives 706,089 versus 831,972 attempted trajectory
steps. The primary history, first sensitivity and counters match the
[fully capped repeated-time run](STAGE-FIELDS.md) bit for bit on CPU.
The remaining physical directions are approximate.

| CPU FP64 control | Free prefix on all copies | Anchored prefix |
| --- | ---: | ---: |
| Point 1, change in log likelihood vs R4 | +0.10593 | −0.00913 |
| Point 2, change in log likelihood vs R4 | −0.11837 | −0.00479 |
| Point 1, relative physical force difference vs capped | 0.23683 | 1.86e-5 |
| Point 2, relative physical force difference vs capped | 0.54948 | 6.01e-5 |

The comparison uses the existing moving FP64 radial projector and
full-angle lensed Plik TTTEEE, Commander TT and raw SimAll EE, with
the same priors and no reconstruction data. The log likelihood changes
by at most 1.58e-10 from the earlier capped log-time calculation. The
largest relative angular derivative discrepancy in the six columns is
4.58e-4. An independent Cobaya CPU process using the same clipy
implementation recovered all four components to within 2.51e-12.

Work and latency differ. One first CPU invocation after lowering took
224.27 s for the anchored version and 206.06 s for the original. The
machine also ran other jobs. No throughput claim follows from those
two observations. The opt-in policy is restricted to the internal
kicks of split HMC. It never changes the FP64 endpoint Metropolis
test. Accuracy on two physical inputs does not establish accuracy on
the posterior or the quality of a long chain.

## Reproduction

Use the [host replay environment](STAGE-FIELDS.md). Construct the
three private imports in separate clean directories.

```bash
flags=(--affine --coupled --stage-fields --selected-saves)
python -m modax_pe.step_limit fixed "${flags[@]}"
python -m modax_pe.step_limit free "${flags[@]}" --source-window
python -m modax_pe.step_limit probe "${flags[@]}" --probe-window
for name in fixed free probe; do
  args=()
  if [[ "$name" = probe ]]; then args+=(--anchored); fi
  PYTHONPATH="$PWD/$name:$PYTHONPATH" JAX_ENABLE_X64=true JAX_PLATFORMS=cpu \
    MODAX_TARGET=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false \
    python -m modax_pe.trial_history dual.npz "$name-result" \
    --axis log --original-quotients "${args[@]}"
done
```

The actual host replay used the same free overlay for both the free
and anchored launches, passing `--anchored` for the latter. The probe
overlay only enables the rule on a tagged output hook. This allows the
`window` option in [pipeline.sh](pipeline.sh) to add the anchored arm
to the six [stage comparisons](STAGE-FIELDS.md). Each pair visits each
launch order three times over the six batches. The `fields` control
uses the same stage and output changes with the cap everywhere.
For a split trajectory the corresponding switch is `--source-window`
after `--selected-saves`. It always activates the primary copy.
