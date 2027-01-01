# Repeated dense output in the four phase systems

[Kernel overlay](reuse_padding.py) · [Paired driver](padding_trial.py) · [Response controller](SHARED-STEPS.md)

## Where the repetitions arise

For phase boundaries $b_j,b_{j+1}$ the static array passed to the
solver contains the clipped times

$$
r_{j,m}=\min\left(b_{j+1},\max(b_j,s_m)\right),\qquad m=1,\ldots,500.
$$

The implementation adds both endpoints and one control marker. The
trajectory that supplies the physical result uses the left endpoint as
the marker. The other live trajectories repeat the first requested time.
The marker selects the time-step ceiling before the first save. It is
part of the solver input even though its output is discarded.

When a wave enters the fluid or streaming system, hundreds of clipped
requests can be identical. A single dense polynomial then produces
identical selected moments at all those ordinals. The proposed change
is local to the generated Rodas5P selected-output loop in modax 0.9.0.
For a fixed accepted step, if two consecutive *internal* request
times are exactly equal, the same normalized coordinate and coefficients
are used. The second evaluation can reuse the first. The loop consumes
all requests up to the right boundary of each accepted step, including
all ties. The initial slot is special. It stores initial data, so the
first dense evaluation always runs. The terminal fallback keeps its
old implementation.

This leaves all writes in place, including clipped values. It leaves the
controller, step sizes, evolution equations, Enzyme tangents, event times,
movement of the observation clock and the selection of physical saves
unchanged. Threads may still diverge. The record counts repeated
requests before conversion to the internal precision. These counts do
not determine time saved. In particular the cost of an implicit step,
the construction of the dense polynomial and all stores remain.

## Experiment

Use 48 distinct physical positions in six groups from the
[banded trial](BAND-FORCE.md), with the passive optical-depth test
enabled on both paths. Each group runs in ABBA or BAAB order. Both
implementations receive identical packed input on the GPU. The driver
checks that all three pairs of compiled GPU images differ, with identical
solver dimensions and thread layouts. The first two groups are included
in numerical checks and excluded from warm timings.

The trial checks equality of step counters and status flags, then
counts unequal FP64 words across the primal and four directional
histories, including signed zero. Each group contains
$5\times8\times164\times500\times25$ numbers. It records the counters,
physical boundaries, requested times, per-column bit counts and
synchronized timings. The reduction verifies the stored timings and
counts. Rechecking the raw history comparison requires a fresh GPU
run because the transient histories are not in the archive.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" padding-time "$POSITIONS"
python -c 'from pathlib import Path; from modax_pe.padding_trial import replay; print(replay(Path("out/padding")))'
~~~

The overlay is enabled only in this experiment. It is regenerated from
the pinned source and checked by reversing the edit. Baseline sampling
and the installed modax sources are unchanged.
