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


## Consecutive programs on a single T4

The comparison scripts use the [DISCO lock and grid](DISCO.md).
Prepare the matched six groups of eight rows using the original FP64
inputs. Keep `out/gpu_samples.csv` running across both programs and
use a single work directory. The isolated ABCMB overlays and private
compiler cache must not propagate into the DISCO process.

~~~bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.disco_inputs \
  "$BASE/out/forcesdouble" paired
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" lane-force "$POSITIONS"
unset ABCMB_KERNEL_CACHE_DIR
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" disco-dual paired
~~~

The second command line for the GPU runs only the native DISCO
gradient measurement. This saves rebuilding a value-only specialization
and repeating the unused 200-mode probe. The measured call still includes
the DISCO background and perturbation computation, CMB projection and
Planck evaluation. The physical input uses a supplied reionization
midpoint and its four derivatives. The interval clocks start with
already prepared device arrays. Report the ABCMB CPU and transfer times
separately. Record the cold call. Exclude the first two calls from
each warm stage summary. The two programs execute consecutively and
can see different device clocks.

After [rescoring the saved spectra](BAND-FORCE.md), run
`python -m modax_pe.band_force_report out "$OLD/out" "$BASE/out/forcesdouble" report.json`.
The separate `same_board` section in the [report](same_board.py) requires
a continuous hardware trace, identical parameter rows, matching
likelihood and prior metadata and DISCO-CMB 1.1.0. It includes the
clock distribution of the timed sections and rejects a gap over
30 seconds. Paired ratios use matched cosmologies. The ABCMB
projection is reused between methods only if the corresponding
history checks pass. Hardware memory samples may miss short peaks.



## Partial T4 run for the layout comparison

The ABCMB half of run v228 used [revision 268cc05](https://github.com/irosphis/ABCMB/tree/268cc054b783324dab79ce1d71f36a3805dd41d6/research/planck/hmc/modax_pe)
and six groups of eight positions. The following values were captured
from the run log before access to the controlling machine was lost.
They are medians of calls two through six for the **evolution stage**
only. The normal report uses means of calls three through six.
The raw bundle and the second program have yet to be recovered, so
these observations are provisional. They cannot supply a new matched
DISCO ratio or a sampling speedup.

| Evolution of eight positions and their responses | Median s | Time relative to all |
|---|---:|---:|
| All directions | 1.060720 | 1.000 |
| Skip a proven-zero optical-depth interval | 0.984441 | 0.928 |
| Also share the early ceiling | 0.968348 | 0.913 |
| Also interleave output lanes | 1.621405 | 1.529 |

The exact-zero shortcut saved 7.19% of stage time. No saved response
bits changed across the six groups under this shortcut. The shared
ceiling saved another 1.63% relative to that arm. Its largest observed
absolute Plik change was about 0.063. Interleaved output took 67.44%
longer than the shared control. Keep the existing output order. The
best next sampling comparison isolates the exact-zero shortcut.

To repeat with a grouped live force, keep the original step ceiling,
output order and thermal solver. The optional `measure` run checks
both response implementations during initialization. It uses the
shortened response in subsequent trajectories. To time a control
under the same schedule, omit only `--passive-tau measure` and choose
a new work directory.

~~~bash
bash research/planck/hmc/modax_pe/planck2018.sh live164 "$INPUTS" "$WORK" \
  --chains 32 --blocks 32 --passive-tau measure --install
~~~

## Live gradients during sampling

The direct `live164` sampler accepts the same cap with `--shared-steps`.
It selects the shared CUDA specialization before compilation. The
optical-depth shortcut is separately selectable with `--passive-tau apply`.
A third switch, `--thermal-rodas hydrogen`, keeps Kvaerno3 for helium
and uses [Rodas5P](THERMAL-RODAS.md) for hydrogen. It also enables the
parallel dense-output reader. The all-species option is excluded from
the direct response because of its measured sensitivity to a discrete
helium transition. The default live settings remain unchanged.

```bash
bash research/planck/hmc/modax_pe/planck2018.sh live164 "$INPUTS" "$WORK" \
  --chains 32 --blocks 32 --shared-steps --passive-tau apply \
  --thermal-rodas hydrogen --install
```

The groups still contain eight distinct cosmologies. Each drift recomputes
the four evolving directions, the primordial derivatives and the Planck
force. Each endpoint uses the unmodified SimAll EE table. The chain
summary stores both the selected evolution and thermal history. Analysis
and paired CLASS checks read these choices before assigning a source label.

## Preliminary T4 measurements on 48 matched positions

[Source revision](https://github.com/irosphis/ABCMB/tree/268cc054b783324dab79ce1d71f36a3805dd41d6/research/planck/hmc)

The ABCMB phase finished on a Tesla T4. The following retained
console summary uses medians of calls 2 through 6. The full paired
report above uses means of calls 3 through 6. Keep the two statistics
separate. Each entry times perturbations and sensitivities for eight
positions. Projection, score, host work and HMC steps are excluded.

| Evolution variant | Median seconds |
|---|---:|
| Original anchored four-copy controller | 1.060720 |
| Omit the passive optical-depth interval | 0.984441 |
| Passive interval plus shared controller | 0.968348 |
| Shared controller plus interleaved writes | 1.621405 |

The passive shortcut reduced this median by 7.19%. Comparing all five
history columns over all six groups detected zero changed bits. The
shared controller saved a further 1.63% of the passive time. It changed
the numerical path. The largest absolute score differences from the
original controller were 0.0628553 for Plik, 0.00030534 for Commander
and zero for SimAll and the prior. The relative norm of the unscaled
gradient change over the stacked 27-vectors was 0.00941. This mixes
different coordinate units. A scientific comparison needs scaled
forces and a reference. CPU rescoring of the two sets of 48 skies
agreed within $4.10\times10^{-12}$ per component. Both used clipy.

Prefer the passive shortcut for further trials. The shared controller
changes scores for little incremental time savings. The interleaved
writer was slower. Access to the execution host was lost during the
subsequent DISCO run, before the raw ABCMB batch files were archived.
These preliminary observations do not provide a same-board DISCO
ratio or a new end-to-end sampling rate.
