# Synchronized evaluation benchmarks

[T4 measurements](workload-t4.json) | [Force decomposition](force-t4.json) |
[Source revision](https://github.com/irosphis/ABCMB/commit/f989e20309a22fead257225b44469606b1504ca4)

On a Tesla T4 a pair of full Planck evaluations took **0.732 s** after
warmup. The same pair with the smooth force took **4.927 s**. A single
forward pass benefited much more from switching methods. The solver
and projection dominate both totals. See [the corrected HMC driver](../TANGENT.md)
for how to use one forward pass per transition.

## Reproduction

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
python hmc/forward/force_shift.py results/workload --data "$PLANCK_DATA" --out results/force.json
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

## Measured cost of one evaluation per position

The device used 15,360 MiB, driver 580.82.07 and JAX 0.8.1. Base
setup took 104.46 s. Preparing the extra options added 1.89 s.
The cumulative peak JAX allocation through the derivative variants was
4,337 MiB. Compilation and initial evaluation are combined in the
first-call column. Shapes, shared kernels and work already compiled
earlier in the process can lower that column for later variants.
Warm entries are componentwise medians over four different pairs
in seconds. The total uses its own median.

| Two skies | First call | Background | Perturbations | Projection | Scoring | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 88.88 | 0.320 | 0.883 | 0.873 | 0.0064 | 2.086 |
| Chemistry | 56.87 | 0.089 | 0.883 | 0.874 | 0.0064 | 1.856 |
| Full | 15.42 | 0.086 | 0.462 | 0.175 | 0.0060 | 0.732 |
| Native with derivatives | 203.75 | 0.675 | 2.786 | 1.962 | 0.0147 | 5.456 |
| Chemistry with derivatives | 120.36 | 0.431 | 2.794 | 1.965 | 0.0147 | 5.194 |
| Full with derivatives | 44.72 | 0.459 | 3.664 | 0.790 | 0.0148 | 4.927 |

Native is the research CUDA implementation with Kvaerno5 and moving
FP64 radial functions. Chemistry specializes the CPU HyRex rates.
Full adds FP64 Rodas5P with aligned transitions, descending order,
lane-local factors and the full-support mixed radial and angular
[projector](../projection/OPTICS.md). It keeps the ordinary step
ceiling. These times exclude the separate [early limiter test](EVOLUTION.md).
For the ten positions, the centered RMS log likelihood difference
against our CLASS control rose from 0.222 to 0.271. The largest
absolute change relative to native was 0.154. The raw SimAll score
did not change at any of these ten positions. The small sample cannot
establish agreement across the posterior.

For historical context the four warm full forward pairs averaged
0.726 s after subtracting the scoring time. The earlier [ABCMB and
DISCO comparison](README.md) gave 14.57 and 0.0797 s per pair.
These figures compare investigations on T4 hardware. The numerical
settings, runtime sessions, approximation schemes and initial inputs
differ. They measure neither equal accuracy nor sampling throughput.

| Method | One position (s) | Two (s) | Four (s) | Positions/s at four |
| --- | ---: | ---: | ---: | ---: |
| Native | 1.148 | 2.086 | 3.827 | 1.045 |
| Extended | 0.366 | 0.689 | 1.323 | 3.023 |
| Compact | 0.379 | 0.678 | 1.398 | 2.862 |

Only the paired comparisons include full support with the new solver.
The other two projectors apply [additional cuts](../projection/SUPPORT.md).
Batching four extended positions increased throughput by 10.5% over
separate calls. Four serial groups of size one took 1.490 s, reduced
to 1.338 s by overlap. Two groups of two took 1.421 and 1.310 s.
This last improvement over an ordinary four-position call is only
about 1%. The grouped serial and overlapping outputs were bitwise
identical. Compared with an unsplit batch of four, grouping by two
changed individual log likelihoods by up to 0.0000143.

## Which term changes the smooth gradient?

[The decomposition](force_shift.py) replays CPU JAX at each pair of
spectra and checks the entire chain rule against the saved GPU forces.
For the smooth log target $F(x,C)$ define $p=\partial_x F$ at fixed
spectra, $q=\partial_C F$ and $J=\partial_x C$. A bar here denotes
the arithmetic mean of the two endpoints. The following is an exact
identity for their finite difference.

$$
\Delta (p+J^T q)=\Delta p+\bar J^T\Delta q+\Delta J^T\bar q .
$$

From native to full, the RMS values over ten positions below use the
coordinate scales recorded in the JSON. No derivative of the discrete
lowE table enters this calculation. The direct term is zero for the
cosmological coordinates at fixed spectra and matched parameters.

| Coordinate | Changed spectrum | Changed Jacobian | Combined |
| --- | ---: | ---: | ---: |
| omega_b | 0.02476 | 0.00021 | 0.02463 |
| omega_c | 0.06435 | 0.00063 | 0.06408 |
| h | 0.04511 | 0.00004 | 0.04508 |
| tau | 0.23539 | 0.00037 | 0.23562 |
| ln(10^10 A_s) | 0.23716 | 0.00036 | 0.23737 |
| n_s | 0.04900 | 0.00010 | 0.04906 |

The displacement of the spectrum within the likelihood accounts for
most of this change. The change in the differentiated map contributes
much less. With the compact window the force looks closer to native,
yet the compact window itself moves one coordinate by 0.295 RMS
relative to full. Error cancellation can make a shortcut appear more
accurate on a small set of inputs. A refinement study and independent
posterior comparison are required to distinguish the sources.
