# Share the cosmological background at equal Rodas5P stage times

[Stage writer](stage_fields.py) · [Eight-stage loop](rolled.py) ·
[Matrix derivative](COUPLING.md) · [Paired replay](stage-fields-host.json)

## Scope

For the 100-state early system, separate the right-hand side into the 25
time-dependent physical coefficients $u(t,p)$ and the active rate
$R(y,u,p_*)$. The remaining inputs $p_*$ are the wave number, region and
two frozen moments. The packed rate uses the same equations for the
monopoles, hierarchy, baryon drag and metric as the unsplit callback.
An independent direction at stage $s$ requires

$$
 R_s=R(y_s,u_s,p_*),\qquad
 \dot R_s=R_y\dot y_s + R_u\dot u_s + R_{p_*}\dot p_*.
$$

A dot here denotes a parameter tangent. Enzyme differentiates both
the Hermite background reconstruction and the packed rate. In Rodas5P
the last three abscissas are all one. Only $(u_s,\dot u_s)$ can be
shared between those three stages. The state, its tangent, rates and
linear solves must be reevaluated. This removes two background pairs
per attempt. Stage one also supplies $\dot u_1$ to the
[common step-matrix derivative](coupling.py), saving a separate sweep.

The generator rejects an unexpected parameter slot, a state-dependent
coefficient program or a different end-time pattern. No reuse crosses
a step, retry, event or mode. The solver still evaluates the time
partials at the start of the step using the full, original rate.
Other phases and the regular modax installation are untouched.

## Checks

The offline replay uses two real thermal histories, 200 modes, 500
times and 25 fields. All 5,000,000 primal values, status arrays and
work counters agree bitwise with the selected-output coupled loop.
The 207,993 attempts include rejected steps. The largest relative
Euclidean discrepancy over the four sensitivity histories is
$1.21\times 10^{-14}$ in CPU FP64. Regrouping the derivative changes
roundoff. The [tests](test_stage_fields.py) also use complex inputs
with moving frozen moments at three distinct stage states.

| SM75 offline build | Static instructions | Local loads + stores | Stack bytes/thread | Registers/thread |
| --- | ---: | ---: | ---: | ---: |
| Selected output, coupled | 19,552 | 7,181 | 15,744 | 255 |
| Also share stage fields | 19,184 | 6,823 | 15,872 | 255 |

Static counts exclude loop frequencies. These are compiler diagnostics.
The change has no default performance claim.

## Reproduce

Use the [selected output replay](SAVES.md) for the control. Create a
second private import tree and use the same physical input archive.

```bash
python -m modax_pe.step_limit fields --step .03 --affine --coupled --stage-fields --selected-saves
PYTHONPATH="$PWD/fields:$PYTHONPATH" JAX_ENABLE_X64=true JAX_PLATFORMS=cpu \
  MODAX_TARGET=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false \
  python -m modax_pe.trial_history dual.npz fields-result --axis log --original-quotients
```

Use the `fields` matrix setting with `selected` output for a six-arm
pipeline run. Each of six independent batches of eight cosmologies
visits all six implementations. Each arm occupies each position once,
and every pair occurs in either order three times. The `coupled` control
performs the original repeated computation using the same selected
output. The `fields` arm changes only that stage calculation.
The stream command accepts `--stage-fields` between `--coupled` and
`--selected-saves`.
