# Matching the physical path across sensitivity copies

[CUDA overlay](shared_steps.py) · [Grouping](groups.py) · [Matched runs](shared_force.py) · [Validation](shared_steps_report.py)

The four-copy [banded response](BAND-FORCE.md) advances four
$(y,\partial_i y)$ problems per mode. The first copy supplies the physical
value. The other three can take longer steps before the first requested
output. Although each copy integrates the same equations, the numerical
physical paths in this interval can differ. In particular a response can
be evaluated along a slightly different background of perturbations from
the one that generates the spectrum.

## Proposed change

Use the [growth and phase bound](GROWTH-GUARD.md) on every live copy
in the two pre-fluid intervals. For $x=\ln a$, mode $k$ in inverse Mpc
and first required output $x_1$, the cap before $x_1$ is

$$
s(x,k)=\max\left(0.03,\min\left(0.12,x_1-x,
0.24\frac{2\times10^{-6}\exp(-x)}{k}\right)\right).
$$

The trial size is the smaller of the adaptive proposal and this cap.
The floor belongs to the cap alone. Rejections can shorten the step
arbitrarily within the solver limits. At later times we use the original
0.03 cap. Value-only error control keeps the live copies in step.
The runtime checks equality of the adaptive counters, saved physical
entries and terminal states for every live copy. All 25 selected
fields remain available to differentiate the downstream optics.

This matches the paths used for the physical fields and variational
equations. We propagate boundary shifts and output-time derivatives.
We do not differentiate the discrete step controller or its decisions.
A shared path still needs a finite-difference check and a comparison
to a more accurate solve.

## Separating two effects

1. **All** uses the established anchored response.
2. **Passive** additionally omits an entire optical-depth sensitivity
   interval only after the [exact zero test](passive.py). The homogeneous
   initial data, coefficients, table values and Hermite slopes must pass
   for that mode. The shortcut must preserve the numerical histories and
   work of every retained copy. Changed bit patterns are counted separately.
3. **Shared** retains the zero test and applies the new cap to every
   active copy. This can change both the physical prediction and its
   derivative. The [live HMC baseline](live_band.py) is unchanged.

Run `suite.sh data upstream shared-force positions.npz` from the same
environment and with the same inputs as the [banded replay](BAND-FORCE.md).
Each of the six groups of eight rows uses a different permutation of
the three calls on identical device inputs. Record synchronized times
and trial counts for all three. The first two groups include compilation
or warmup. Report all orders and summarize the final four. Save the
original and shared spectra, likelihood terms and gradients for direct
comparison and independent rescoring. Only the early CUDA image may
differ. Subsequent images must match the original SHA-256 digests.


## Optional GPU write layout

A sensitivity trajectory emits a primal and a tangent at each save.
In the original device code, adjacent lanes writing the same moment
address rows that can be more than 100 kB apart. The
[optional writer](lane_saves.py) permutes the existing output buffer.
It changes neither its size nor the ordering of the scalar arithmetic.

For groups of $g=8$ lanes, trajectory $i=gI+r$, slot $s=gS+q$,
flattened field $j$ and $w$ scalar fields per slot, write

$$
(i,sw+j) \longmapsto (gI+q,\,g(Sw+j)+r).
$$

When eight lanes reach the same output, their FP32 writes now fit in
one aligned 32-byte sector. Different adaptive step counts can still
lead to divergent saves. Incomplete tiles keep the old addresses.
A transpose on the returned JAX array restores the original ordering
before the solver undoes the trajectory permutation. The synchronized
measurement includes restoration.

Use `lane-force` in place of `shared-force` for the extra arm. It is
adjacent to the shared control, alternating which goes first. All
control measurements retain their relative order. The audit compares
every returned history bit on the device, including signed zero, along
with status words and counters. Changed work or a changed bit disqualifies
the layout from selection as an equivalent optimization. A shorter
write span alone is insufficient to justify using this option.
