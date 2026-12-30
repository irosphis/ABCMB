# Exact zero optical-depth sensitivities on individual intervals

[Detection](passive.py) · [Device layout](reader.py) · [Checks](test_passive.py)
· [Two-cosmology measurement](passive-host.json) · [Sampling driver](physical_run.py)

## When the fourth tangent has no work

For fixed time $t=\ln a$ and one interval the linear perturbations
satisfy $y'=A(t,p)y$. Differentiation with respect to optical depth
gives

$$
 u'=A u + (\partial_\tau A)y,\qquad u=\partial_\tau y.
$$

If $u$ vanishes after translating the incoming event and
$\partial_\tau A=0$ throughout the interval, the unique solution
is $u(t)=0$. The background depends on the cosmology. The fourth
tangent of its interpolant can vanish over an early interval even
though it will be nonzero later.

For the compact, fixed-knot reader the test requires all of the following.

* All 103 input tangents vanish, including frozen fields. The six
  cosmological constants have zero fourth tangent. Wavenumber, regime
  and the branch parameter have zero tangent by construction.
* The coordinate column is shared, finite and strictly increasing.
  An interval of positive length must lie inside that grid.
* All eight table values and all eight Hermite slopes in the fourth
  direction vanish for the relevant cells. The first nonzero node
  can affect the preceding cell. Leave one additional complete cell
  as a rounding guard and use a strict inequality at its left edge.
  An identically zero column needs no guard inside the grid.

These are exact comparisons. The rule can miss a saving when a tiny
derivative is present. It never applies a tolerance to the derivative.
Re-evaluate the test at each interval entry. The code still translates
the UFA, fluid and RSA boundaries and [moving outputs](MOVING-SAVES.md).
A nonzero time derivative of an observation can contribute even when
the fixed-time derivative is zero.

## Execution

Use the [anchored solver](ANCHOR.md) with a separate final cohort
of optical-depth copies. The primary trajectory and two adjacent
followers run as before. An eligible fourth copy receives identical
start, end and save times. It spends zero attempts in the stepping
loop. The primary supplies the physical history for every mode.
All buffers have the same static extents and the modax kernel source
is unchanged. The grouping costs and partial warps still matter.

Require identical counters and primal results within the live
follower cohort. Require zero counters and zero fixed-time tangents
at every omitted output and endpoint. A failed check invalidates
that mode. The seventh work entry is the number of omitted attempts,
deduced from the corresponding active follower. The total is
$N_{\rm primary}+3N_{\rm follower}-N_{\rm omitted}$.

## Direct FP64 replay on CPU

Both runs use two physical parameter sets, 200 modes, 500 output
times, 25 fields and five columns. The SHA-256 digests of all
25,000,000 saved values coincide, including the four derivatives.
Status arrays and the first six work entries match exactly.
The full input hashes and kernel settings are in the JSON above.

| Interval | Omitted rows | Baseline attempts | Avoided attempts |
| --- | ---: | ---: | ---: |
| 1 | 275 | 289,163 | 27,677 |
| 2 | 273 | 4,338 | 785 |
| 3 | 124 | 249,105 | 26,671 |
| 4 | 0 | 163,548 | 0 |
| Total | 672 | 706,154 | 55,133 |

This saves 7.81% of attempted steps. Different stages have different
costs. Use the synchronized GPU measurement for timing.

~~~bash
export MODAX_TARGET=cpu JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export XLA_FLAGS=--xla_cpu_enable_fast_math=false
python -m modax_pe.step_limit joint --selected-saves --source-window --directed --stage-storage
export PYTHONPATH="$PWD/joint:$PYTHONPATH"
python -m modax_pe.trial_history dual.npz ordinary --axis log --unrolled --anchored --merge-saves
python -m modax_pe.trial_history dual.npz elided --axis log --unrolled --anchored --merge-saves --passive-tau
~~~

For the optimized or core sampling schedules, `--passive-tau measure`
runs both variants on four paired groups at initialization, alternating
which is timed first, and rejects any changed history before sampling.
Use `--passive-tau apply` to omit the timing experiment. Both modes
use the reduced path during sampling. No change to the independent
FP64 endpoint kernel or to the Metropolis ratio.
