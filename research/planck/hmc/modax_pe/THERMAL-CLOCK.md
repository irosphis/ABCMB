# Sensitivity of the hydrogen integration clock

[Trace program](thermal_clock_trace.py) · [Adaptive scheduling](thermal_clock.py) ·
[Neighbour design](clock_pairs.py) · [Rodas5P](THERMAL-RODAS.md) ·
[Reverse-path audit](INFERENCE.md#a-one-ulp-return-error)

## Why investigate the step controller?

In the 32-chain observer run, a single reverse proposal returned with
a one-ULP reduction in baryon density. The numerical result changed
by 0.00150 in log acceptance ratio. The [stored endpoints](endpoint-balance.json)
satisfy the independent Gaussian-density identity to within
$2.25\times10^{-13}$ in the hydrogen run. The discrepancy is specific
to a fresh numerical solve at a slightly different input. No observed
decision changed. The original lowE table index also stayed fixed.

The CPU trace uses the [recorded inputs](thermal-neighbours.json),
two duplicates and four further neighbours. It records the accepted
knots, failed trial counts, dense output times and the corresponding
states. Helium always uses the original Kvaerno3 method. Each hydrogen
phase stops at the first accepted step satisfying its own HyRex event.
In particular, the two-photon phase ends when $t=\ln a> -\ln 701$.
The next phase starts from the last available uniform sample. Two
solutions with the same total step counts can still start their next
phase at different times.

## Observed scalar two-photon results

The four development runs used FP64 on an AMD EPYC 9V74 CPU with
the 164-mode model. Values below are from the instrumented HyRex
phase only. The first two rows use the same atomic rates and
Rodas5P with different adaptive controllers.

| Clock or integrator | Accepted trials for the pair | Rejections | Saved samples | Maximum absolute electron fraction change on shared times |
|---|---:|---:|---:|---:|
| Default I controller | 86, 86 | 11, 11 | 1699, 1700 | 4.16e-8 |
| PI with P = 0.4 and I = 0.3 | 109, 109 | 4, 4 | 1687, 1680 | 1.34e-7 |
| Kvaerno3 for the two-photon phase | 316, 316 | 23, 23 | 1681, 1681 | 5.02e-14 |
| Binary step proposal | 86, 86 | 12, 12 | 1710, 1710 | 1.11e-15 |

With the original controller, the difference between the 50th
accepted times reached about $5.31\times10^{-4}$. The discrepancy in
electron fraction was already present before either event. The event
therefore cannot explain all the amplification. Comparing samples by
index after the event would also mix distinct evaluation times.
With the binary proposal, the two following phases retained 7,602
and 5,487 samples respectively for each of the eight inputs.
The largest electron fraction changes in the first pair were
$1.14\times10^{-17}$ and $4.48\times10^{-18}$ on these common grids.

These are pointwise observations from an exploratory CPU trace. Raw
phase files had not been archived when access to the execution host
was lost. The packaged replay and the population study below require
execution. No batch speedup, improvement in absolute accuracy or
general restoration of reversibility follows from this pair.

## Controller

The Diffrax controller first tests the current step on the original
FP64 norm, deciding which state and start time $t$ to carry forward.
Let $h$ be its next proposed duration. For normal widths define
$e=\lfloor\log_2 h\rfloor$ and

$$
 Q(h) = 2^{e-8} \operatorname{round}_{\rm even}(h\,2^{8-e}).
$$

The next end time is $t+Q(h)$. The scalar grid introduces at most
$2^{-9}$ relative error in the proposed duration apart from ordinary
arithmetic rounding. The next trial still has to satisfy the original
error criterion. Rejecting a step does not advance the clock.
Step scheduling is the only discretized quantity here. The physical
parameters, states and reaction rates keep their original precision.
The first duration remains the one chosen by HyRex.

Within a step cell the derivative of the duration vanishes. The
total-time derivative still includes the moving start. This rule can
suppress continuous feedback from last-bit differences into the step
sequence. It can also introduce new discontinuities where the proposed
width crosses a cell boundary. Changing the event bracket changes
the numerical model. Evaluate neighbouring points, absolute accuracy,
component likelihoods and the actual posterior before adoption.
Both the value path and the live physical response accept this choice.
For `live164 --thermal-rodas binary`, every drift recomputes the six
spectral columns. The tangent of the *rounded duration* is zero within
a bin. The state and the start time still carry derivatives. Check
directional differences at several scales before interpreting the
force. Use separate checkpoints for the three thermal controllers.
The original SimAll table enters the endpoint acceptance probability.

## Reproduction

From the pinned [research environment](RUN.md), with the module path
set, use separate CPU processes for the phase probes. The original
one-ULP inputs are included. Each mode writes its own arrays and JSON.

~~~bash
for method in hydrogen binary pi late
do
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MODAX_TARGET=cpu \
        python -m modax_pe.thermal_clock_trace "$WORK/knots" "$method"
done
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MODAX_TARGET=cpu \
    python -m pytest -q modax_pe/test_thermal_clock.py modax_pe/test_thermal_rodas.py
~~~

The physical replay uses the same [input archive and environment](THERMAL-RODAS.md)
as the three-way thermal comparison. The binary arm replaces the
all-species arm. Kvaerno3 and hydrogen-only Rodas5P remain as controls.
The optional second pass follows the timed portion on the same device.
It changes one of the first four coordinates by one FP64 interval
with both signs balanced within each 16-row group. Across 72 groups,
each row index covers each coordinate and sign nine times. Repeating
six complete original groups checks deterministic evaluation. The
analysis requires exact same-input spectra, counters and scores.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" regimes "$POSITIONS" \
    --thermal-replay --binary-clock
python -m modax_pe.thermal_sky_report out "$PAIRED" "$TIGHT" comparison.json
~~~

The report separates the 1,152 timed physical positions from 1,152
neighbours and 96 repeated evaluations per method. Its score deltas
are changes in the computed values. They are not derivative estimates.
The new opt-in sampler spelling is `combined164 --thermal-rodas binary`.
Keep this experimental target separate from both original chains.
