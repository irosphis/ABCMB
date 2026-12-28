# Eight-chain comparison on the Planck posterior

This experiment tests whether throughput for batches of eight distinct
cosmologies survives recombination, lensed spectral projection and the
full Planck score. Use the [two-row FP64 comparison](README.md) for a
test with matched integration ceilings and full-precision projection.
The settings below instead reproduce the [mixed projection](../reference/MIXED.md)
of the existing CUDA posterior to measure practical inference costs.

## Fixed and varying components

* Both methods evaluate Planck 2018 Plik TTTEEE, Commander TT and the
  original raw SimAll EE table with 21 sampled foreground and calibration
  parameters and six cosmological parameters. The lensed spectra include
  deflection. Reconstruction is off. The [model and priors](../reference/README.md)
  and the uniform physical h prior are unchanged.
* Each uses ABCMB's background, the same CPU HyRex rate implementation,
  200 modes, 500 output times, 103 states, float64 evolution and the
  common projector. Only the local radial integrals and the angular
  correction use single precision. The angular fraction is 0.125 with
  full radial support. Both use the native conformal-time producer.
* Cooperative CUDA uses its phase-dependent ceiling. The compact modax
  reader uses the 0.03 ceiling in log scale factor with the isolated
  one-line [control](step_limit.py). This compares two production
  candidates, including the different step policies and coefficient
  interpolation. The unmodified modax package is measured separately.
* The proposal is [fixed-length HMC](../TANGENT.md) with five steps of
  size 0.285, a frozen quadratic expansion, the attenuated-amplitude
  transformation and a conditional foreground update. Each proposal
  receives a fresh direct Boltzmann solution and complete endpoint
  score. SimAll remains in the accept/reject step. The expansion comes
  from an earlier ABCMB run on CUDA and affects only the proposal.
  This run measures direct forward solves at **endpoints**. For four
  physical sensitivity columns at **every drift** use [direct HMC](DIRECT.md).
* The 96-round CUDA control shares the new modax run's initial seed to
  compare costs. Accept/reject decisions can diverge immediately. Do not
  use these two streams as independent samples for a significance test.
  The earlier 4,096-round CUDA chains have their own independent seed.

## Optional choice of late equations

The final `check-reduced` argument below enables a single choice
before the modax chains start. The [compact configuration](live.py)
uses 103 ODE components throughout. Its reduced variant omits states
with exactly zero right-hand sides in the last two regimes, carrying
their entry values and derivatives as constants. Both read the same
compact background and use FP64. See [frozen.py](frozen.py).

The [selector](select_reader.py) evaluates both solvers on 384 distinct
cosmologies from earlier, independent chains. The candidate is selected
only if the median synchronized time per batch improves, the maximum
absolute difference in total log likelihood is at most 0.001, and the
number of SimAll differences larger than 1e-9 is zero. These are local
engineering checks. They do not certify agreement with CLASS. The
limit is specified before the measurement. It has no role in a
Metropolis decision. A failed optional GPU process leaves the compact
reader selected. Check the stage exits and out/selection.json when
present. The actual reader is in the chain header. Omitting
`check-reduced` always uses the original compact reader.

## Run

Follow [the main instructions](README.md) to prepare independent JAX
and Cobaya environments, WORK, HMC, DATA and the upstream checkout.
PILOT contains the unchanged anchor.npz and summary.json from the
existing second-order pilot, or from a complete run that preserved its
anchor and header. The executable validates the anchor hash and settings.
REFERENCE is the [384-position CLASS control](../reference/REPLAY.md).
Its physical rows are ordered as 96 times by four chains. The eight-row
timing reshapes two consecutive groups into one batch and restores the
original time and chain axes before estimating uncertainty.

```bash
cd "$WORK"
python "$HMC/forward/recompute.py" collect "$REFERENCE" positions.npz
(
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,clocks.mem \
        --format=csv -lms 250 > gpu_samples.csv &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" ensemble \
        "$PILOT" "$WORK/positions.npz" 2048 check-reduced > run.log 2>&1
)
cp gpu_samples.csv out/
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
variant=$(python -c 'import json; print(json.load(open("out/ensemble/summary.json"))["config"]["evolution"]["variant"])')
candidate=out/pairedmodax
if [ "$variant" = reduced ]; then candidate=out/pairedreduced; fi
python -m modax_pe.paired compare "$REFERENCE" out/pairedcuda "$candidate" paired.json \
    --bands-data "$DATA"
python "$HMC/reference/diagnose.py" --gpu out/ensemble --out diagnostics
python "$HMC/reference/replay_tangent.py" --data "$DATA" --gpu out/ensemble --out replay.json
python "$HMC/reference/contours.py" diagnostics/gpu --out modax-Planck
```

Check the exit files and compare the recorded completed rounds to the
requested length. Use a separate Cobaya installation to verify the
stored skies, including both eight-row replays.

```bash
CLIPY_NOJAX=1 python "$HMC/reference/verify_saved.py" "$DATA" cobaya.json \
    out/paired*/batch_*.npz out/ensemble/seed.npz
```

## Separate arithmetic and coefficient controls

The 2048-round chain uses the chosen FP64 reader throughout.
The following independent comparisons use the original compact
configuration with all states as the baseline in every case.
When time permits after sampling, two independent processes replay
the same 384 coordinates. The first changes the ODE and its sparse LU to
single precision. JAX x64 stays on for the surrounding computation.
The second keeps double precision but uses all 60 coefficient fields.
This tests the cost of reconstructing coefficients inside each RHS.
Neither changes a decision in the saved chain. Both compare to compact
FP64 modax at the same step ceiling. Check pairedreduced.exit, pairedsingle.exit and
pairedtable.exit for success before running the corresponding commands

```bash
python -m modax_pe.paired compare "$REFERENCE" out/pairedmodax out/pairedreduced \
    late.json --modax-control --bands-data "$DATA"
python -m modax_pe.paired compare "$REFERENCE" out/pairedmodax out/pairedsingle \
    single.json --modax-control --bands-data "$DATA"
python -m modax_pe.paired compare "$REFERENCE" out/pairedmodax out/pairedtable \
    full.json --modax-control --bands-data "$DATA"
```

With `--modax-control` the `replay_to_modax` change is the alternative
minus the compact FP64 reader. The code rejects differences in other
integration options, generated kernel, versions, projection, physical
positions or stored input scores. The earlier CUDA comparison labels
its first method `cuda` in the timing table. These comparisons label
the first method `modax_control`.

## Interpretation

One HMC round advances all eight chains by one transition. Time per
round includes one batched direct score, five cheap proposal steps,
the correction and a foreground update. The separate timing at the
384 retained positions excludes the proposal and foreground transition.
The optional `--bands-data` argument requires a CPU JAX process and
the Planck data. It decomposes the matched mean shifts using the
[Plik midpoint identity](../reference/spectral_shift.py). Each pair
uses the same original chain weights. The log likelihood difference
is split into multipole bands with separate Commander and raw SimAll
changes. Integrating weighted covariances over the path must recover the
independently computed total shift. A particular spectral band can
identify where a difference matters without identifying its physical cause.

The matched point comparison excludes two initial synchronized calls
per backend from timing but retains **all** scores for accuracy. Report
the session wall clock, startup and pilot cost separately.

All three scores at a matched point share the same prior. Importance
ratios use log likelihood differences relative to the original sampled
distribution. The [paired estimator](../reference/paired_endpoints.py)
preserves the original chain order and uses the difference of the two
self-normalized influence functions. A reweighted shift and the
difference of independent chain means have different Monte Carlo errors.
The estimates do not license a claim of negligible model bias.
