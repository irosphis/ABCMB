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

## Matched sensitivity results on a single T4

[Source](https://github.com/irosphis/ABCMB/tree/268cc054b783324dab79ce1d71f36a3805dd41d6/research/planck/hmc/modax_pe) · [Full comparison](same-board-t4.json) · [First group attribution](same-board-parts.json) · [Independent ABCMB rerun](same-board-repeat.json) · [Private data bundle](https://drive.google.com/file/d/1_QFDeSNiGrvTTw25dUE_7BC1RRST7N0Q/view)

Run v235 finished both programs on one 15 GiB Tesla T4. Each row below
uses the same 48 physical positions in six groups of eight. Timings are
arithmetic means of the four warm groups, calls 3 through 6. Both programs
evaluate 164 evolution modes and the full Plik TTTEEE, Commander TT and
SimAll EE likelihoods without the reconstruction likelihood. The
smooth force omits the integer lookup derivative. See the `same_board`
section in the JSON. The older `times_s.conditional_disco` row refers to
a separate session retained for historical comparisons.

| Method | Evolution ms | Projection and score ms | Sum ms | Sum / DISCO | Median clock MHz |
|---|---:|---:|---:|---:|---:|
| ABCMB, anchored | 1060.75 | 240.72 | 1301.47 | 1.276 | 1305 |
| ABCMB, skip proven-zero intervals | 982.72 | 240.72 | 1223.45 | 1.200 | 1320 |
| ABCMB, also share the early ceiling | 969.88 | 240.88 | 1210.76 | 1.187 | 1312.5 |
| ABCMB, also interleave writes | 1616.77 | 240.88 | 1857.65 | 1.822 | 1350 |
| Conditional DISCO | 855.76 | 164.00 | 1019.77 | 1.000 | 1477.5 |

The zero check removes 78.02 ms from evolution with **no changed history
bits** in any of the five columns. This allows reuse of the anchored
projection in the table. Of the remaining 203.68 ms difference, 126.96 ms
(62.3%) comes from evolution and 76.72 ms (37.7%) from projection plus
scoring. The next projection experiment [factors the response through
five source fields](LIVE-SOURCES.md). Timing an entire fit requires a
separate sampling run.

Sharing the early ceiling removes another 12.69 ms from the sum, with
a centered log likelihood difference of 0.0234 RMS and a 2.66% median
change in the scaled cosmological force relative to the anchored
implementation. No lowE bin changed in that comparison. Interleaving
writes reproduced the shared history exactly and increased evolution
time by 66.7%. Keep the original layout and prefer the exact zero check
when testing a live sampler.

DISCO received the ABCMB reionization midpoint and four derivatives.
The two codes use different physics and grids. The centered log likelihood
difference between shared ABCMB and conditional DISCO was 1.022 RMS.
SimAll changed in 44 of 48 rows. A comparison of the two timings does
not establish interchangeable posteriors. The maximum discrepancy when
a CPU Cobaya process rescored each of the three saved sets of skies was below
$4.33\times10^{-12}$ per component. Both adapters use clipy.

ABCMB produced the host data in 1.168 s per warm group and spent another
65.95 ms on device preparation, outside the table. Host work can overlap
device calls across independent groups. DISCO includes its background
in the timed evolution. The two GPU programs ran consecutively with a
maximum telemetry gap of 0.349 s. The sampled process-window peaks were
9247 MiB for ABCMB and 14649 MiB for DISCO. Both measurements include
other allocations on that device. Short peaks can be missed.

The ABCMB run reused three archived solver images. Its first anchored
evolution took 45.39 s and its first shared column projection 94.62 s.
The first conditional DISCO call took 983.12 s after grid setup.
The private bundle includes cache provenance, package locks, runtime
samples, calls and a checksum manifest. Its SHA-256 is
`b06c9f5bbada06a9d5db83ad544bda4f838a63e5d2919796462d1a530a32ba04`.

### Repeatability across T4 sessions

The ABCMB outputs of the interrupted v228 run were recovered. Replaying
the same revision and input produced identical adaptive counters, work
and lowE scores in both sessions. The maximum absolute Plik change was below
$2.98\times10^{-7}$ for the anchored arm and $1.56\times10^{-7}$ for
the shared arm. The relative norm of the stacked scaled gradient change
was below $10^{-8}$ for each column implementation. The alternative
transpose projection had a larger relative change of $8.71\times10^{-7}$.
Cross-session floating-point differences
are distinct from the within-session bit comparison of saved histories.
Only v235 supplies the paired DISCO numbers above.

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
