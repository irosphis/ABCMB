# Carry the state selector through continuous output

[Selector and kernel extension](selected_saves.py) · [Reader](reader.py) ·
[Physical arrays and compilation record](selected-output.json) · [Tests](test_selected_saves.py)

## The useful part of a dense save

The early ABCMB interval has 100 active equations. Its observable
fields and the fields required by the moving-time correction use
28 of them. The subsequent systems use 18 of 34 and 7 of 7. All active
equations and **all interval-end states** must still be evolved.
The internal time steps are distinct from the 500 requested times.

Let $P$ be a constant row selector. A Rodas5P continuous extension,
with $r=(t-t_n)/h$, is

$$
y(r)=(1-r)y_n+r\{y_{n+1}+(1-r)[w+r(d+r c)]\}.
$$

Here $w,d,c$ are fixed linear combinations of the eight stage
increments. Applying $P$ commutes with each combination. For a
fixed-time sensitivity $S_i$, $\partial_i(P y)=P S_i$.
The same selected coordinates apply to each direction. The separately
computed $P F\,\partial_i t$ at moving output times still needs the
auxiliary primal fields. This is why 28 rather than 25 components are
read before the first transition. The correction and the UFA, EFA and
RSA logic are unchanged.

## Implementation

The pinned modax 0.9.0 generator already restricts interpolation to
selected states in a primal-only run. With sensitivities it normally
extends the entire state, evaluates the background table at each save
and differentiates the general hook. The [isolated build](step_limit.py)
now has a separate opt-in switch for ABCMB's literal selection hooks.
It uses the same dense weights, reuses the two dead work arrays, sizes
the third coefficient and output buffer for the packed columns, and
writes the original order. The RHS and its sensitivities still read
the time-dependent upstream table throughout integration.

Only the selector factory marks eligible hooks. The structure, declared
state list and number of columns must agree. Arbitrary hooks, systems
publishing to downstream readers, full-state history requests, explicit
solvers and second derivatives retain the general implementation.
All patches are restricted to a scratch copy of the pinned distribution.
The verifier reverses them and checks the original source digest.

## Two physical histories

The coupled-stage control and selected build produced identical FP64
CPU histories, status and adaptive counters. The complete history has
$5\times2\times200\times500\times25=25{,}000{,}000$ numbers
and 207,993 physical attempts including rejections. The initial physical
data and JAX options are in the linked record. The first-call costs there
include compilation inside the host callback. They are unsuitable for a
warm speed comparison.

For a single FP32 direction in the early system, offline SM75 compilation
reduced per-thread stack from 17,520 to 15,744 bytes. Register count
remained 255 and static instructions changed from 19,496 to 19,552.
Dynamic work depends on the number and location of requests for output.

## Reproduction

Run each overlay in a new interpreter with the HMC imports configured as
in [the coupled-stage comparison](COUPLING.md). The two destination
directories must be fresh.

```bash
python -m modax_pe.step_limit control --step .03 --affine --coupled
python -m modax_pe.step_limit selection --step .03 --affine --coupled --selected-saves
for name in control selection; do
  PYTHONPATH="$PWD/$name:$PYTHONPATH" JAX_ENABLE_X64=true JAX_PLATFORMS=cpu \
    XLA_FLAGS=--xla_cpu_enable_fast_math=false MODAX_TARGET=cpu \
    python -m modax_pe.trial_history dual.npz "$name-result" --axis log --original-quotients
done
```

For a split trajectory insert `--selected-saves` after any kernel flags
and before `--chains`. With the six-batch GPU driver, the last argument
below also requests a separate full-output control on the same inputs.
The two schedules differ only in how the observation is formed.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline "$WORK/positions.npz" \
    4 0 6 single off off off off off bessel bounded panels response coupled off selected
```
