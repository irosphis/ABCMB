# Synchronized evaluation benchmarks

Run on a CUDA 12 device with the environment in
[the endpoint notes](../TANGENT.md). Work in research/planck. Keep
the CLASS inputs in their own environment. Each destination must be new.

```bash
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python hmc/forward/evolution.py results/evolution --differences --meter
python hmc/forward/optics.py results/projection --descending
python hmc/forward/workload.py results/workload --data "$PLANCK_DATA" \
  --ode-method rodas5p --align-events --descending --register-factors --derivatives --pipeline
export JAX_PLATFORMS=cpu
for k in evolution projection
do
  python hmc/forward/evaluate_variants.py "results/$k" --data "$PLANCK_DATA" \
    --control results/class --out "results/$k.json"
done
python hmc/forward/summarize_workload.py results/workload \
  --control results/class --out results/workload.json
```

* Evolution uses one background per pair. The T4 study includes full
  spectra, six sensitivities, transition control, ordering and solve
  precision. Three central difference radii use independently adapted
  trajectories. These are local derivative checks.
* Optics shares one perturbation solve between all projector variants.
  Compare extended and compact to mixed for the additional window effect.
* Workload recomputes the full path per method. Both the primal and
  derivative calls score raw Plik TTTEEE, Commander TT, SimAll EE and
  priors. The derivative combines the three smooth terms only. Widths
  1, 2 and 4 share the prepared model. The second and third widths
  can reuse compilations. The paired width also runs a derivative pass.
  First calls, median warm times and setup are separate. Timings
  include synchronization and solver status checks. They exclude file
  output and HMC dynamics. JAX peak memory is cumulative in the process.

## Where does the integrator spend time?

[The optional meter](meter.py) builds separate copies of the aligned
Rodas5P kernel via CuPy 13.6.0. It runs the plain and instrumented
copies on the same input array as the XLA kernel. The latter writes
clock64 differences for each trajectory and for each physical regime.
The final column counts trials, including rejections. Summing it over
the four regimes must recover the solver counters. The other columns
partition the elapsed trial cycles. The meter checks the saved histories
and status words against the corresponding XLA result. Its output never
enters an inference call.

A block barrier precedes each reading. Parallel blocks can overlap in
time. The sum of cycles measures aggregate block residence in the
instrumented kernel. It is unsuitable for reconstructing elapsed batch
time. Cross-check the measured slowdown, register counts, shared memory
and spill storage against the plain copy. Warm XLA timings for each
method come from the uninstrumented path. A failed optional profile is
recorded separately.

## Concurrent CPU background and GPU evolution

The optional pipeline experiment reuses the warmed extended projector,
the specialized HyRex implementation and the original sequence of
four physical positions. It tests groups of one and two positions
within a batch. Once one background is ready, a single host worker
prepares the next one while the calling thread submits the current
perturbation and projection kernels. The last stage concatenates
the four spectra in the original order and evaluates the complete
Planck target once. No sampler step depends on a future position.

For each group size, compare overlap to serial execution of the same
groups, and then compare both to the unsplit four-position timing.
Smaller groups can cost more than the overlap saves. The first pass
includes compilation for slicing and joining. The method order alternates.
Intervals are synchronized wall times from a shared host clock, including
transfers and dispatch. They do not measure kernel residency. Bitwise
agreement with the grouped serial run is required on each input. The
maximum differences to the unsplit run are recorded separately.
