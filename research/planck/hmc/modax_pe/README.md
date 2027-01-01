# ABCMB perturbations with modax and Enzyme

## Results on one Tesla T4

These runs use six LCDM parameters and 21 nuisance parameters. A fixed
response built from 16 direct spectral Jacobians supplies the proposal
force. Every physical proposal gets a fresh lensed ABCMB spectrum and
an acceptance test with full Plik TTTEEE, Commander TT and the original
SimAll EE table. The reconstruction likelihood is off.

| Hydrogen steps | Chains | Retained | Warm proposals/s | Minimum bulk ESS/s in sampling blocks | Including initialization |
|---|---:|---:|---:|---:|---:|
| [Rodas5P](INFERENCE.md) | 32 | 9,216 | 37.24 | 16.33 | 7.47 |
| [Rodas5P](WARP.md#t4-observer-results-at-164-modes) | 64 | 18,432 | 37.54 | 15.86 | 9.24 |
| [Binary widths](BINARY-HMC.md) | 32 | 9,216 | 36.42 | 15.93 | 6.80 |

The minimum is over all 27 coordinates. The last column includes
in-process compilation. All three runs exclude environment setup, CUDA
prebuild, pilot construction and post-run checks. Doubling the chain
count amortized initialization while warm throughput barely changed.
For the two 32-chain runs the largest log-ratio discrepancy in the
last 256 fresh reverse solves fell from 0.00150 to 2.05e-12 with binary
widths.
The binary run's tilt differs from the base-resolution CLASS chain by
0.077 posterior SD, or 3.11 combined Monte Carlo standard errors.
[Parameter estimates, corner plots, checksums and limitations](BINARY-HMC.md).

### Live spectral gradients

On the [same physical T4](SHARED-STEPS.md#matched-sensitivity-results-on-a-single-t4)
the ABCMB evolution, projection and score took 1.223 s for eight
positions with live derivatives and the exact passive-response shortcut.
Conditional DISCO took 1.020 s, with a supplied reionization midpoint
and derivatives. The comparison excludes host preparation. The physics
and grids differ. These are component timings for two gradient paths.

[Adjacent draws in four retained samples](LAG-MOTION.md) show that
the three-drift trajectories preserve substantial correlation even
on accepted moves. This motivates the one-rotation experiment.

With the [live 164-mode profile](BAND-HMC.md) the eight-chain
three-drift run took 69.65 minutes on a Tesla T4. It retained 3,072
draws, with a maximum R-hat of 1.0062 (rounded up) across all 27
coordinates. The minimum bulk ESS per second increased from 0.0673
to 0.2426 compared with the earlier FP64 session. The comparison
separates cache costs and tests the mixed numerical target against
a separate CLASS sample. For the [split profile](BANDED-CHAINS.md),
a fixed force generates proposals and a fresh physical solve supplies
each endpoint.

The [experimental single-rotation proposal](https://github.com/irosphis/ABCMB/blob/95ab7b37fb037af340df982c3127dbce6d51f711/research/planck/hmc/modax_pe/LIVE-ROTATION.md)
and [thermal derivative checks](https://github.com/irosphis/ABCMB/blob/95ab7b37fb037af340df982c3127dbce6d51f711/research/planck/hmc/modax_pe/THERMAL-DERIVATIVES.md)
live on a separate branch. The 32-chain live rotation still needs an
end-to-end GPU measurement.

## Guides and experiments

[Observer-only Planck run](OBSERVER.md) · [Matched DISCO comparison](SHARED-STEPS.md) ·
[Five-field Planck inference](INFERENCE.md) · [Eight-chain live gradients](BAND-HMC.md) · [Banded 164-mode Planck chains](BANDED-CHAINS.md) · [Compact optical profiles](../projection/COMPACT.md) · [Run full Planck HMC](RUN.md) · [CPU–GPU scheduling limits](BOTTLENECKS.md) ·
[32-chain T4 results](PLANCK-CHAINS.md) · [Foreground mean estimators](FOREGROUND-MEANS.md) · [Frozen HMC coordinates](ACTIVE-FRAME.md) ·
[Live gradients and foreground updates](MULTIPLE-TRY.md#live-four-direction-force-16-chains) ·
[CPU and device thermal histories](THERMAL-DEVICE.md) ·
[Direct optical and matter saves](PHYSICAL-SAVES.md) ·
[Time projection before wave expansion](../projection/TIME-PANELS.md) ·
[Fresh spectral gradients](LIVE-GRADIENTS.md) ·
[Inline thermal solves](THERMAL-LU.md) · [One warp per mode](WARP.md) · [32-chain moving run](ROUND-PIPELINE.md) ·
[Thermal scheduling at acceptance](THERMAL-VALUES.md) ·
[32-chain quintic vs cubic](PRIMARY-CHAINS.md) · [Batch angular transforms](PRIMARY-REPLAY.md) ·
[Sparse primary power and gradients](../projection/MULTIPOLES.md) ·
[Precision, memory and posterior shifts](PRECISION-CHAINS.md) ·
[16-chain results](PHYSICAL-HMC.md) ·
[Same-board timing against DISCO-EB](INTEGRATED.md#same-board-result) ·
[Phase-specific responses](FOLLOWERS.md) ·
[One FP64 solve per proposal](PILOT-RESPONSE.md#planck-2018-on-one-tesla-t4) ·
[Sharing a physical gradient](SCHEDULES.md) · [Target accuracy](../reference/PHYSICAL-PAIRS.md) ·
[DISCO comparison](ARCHITECTURE.md)

This is an opt-in scalar LCDM backend. The default ABCMB model and the
cooperative CUDA implementation remain available. The comparison uses the
same two Planck input rows, the same 200 physical wavenumbers, 103 evolved
components, 500 moving save times, 25 retained fields and a common double
precision projector. There is no surrogate for a theory evaluation.

The [fitted 32-chain sampler](PLANCK-CHAINS.md) reached 20.02 physical
proposals per second after warmup on a T4, up from 16.43 for the
[batched angular transform](BATCHED-CHAINS.md). It uses a fixed affine
force, a direct mixed-precision endpoint, two thermal workers and a
projected time integral. With first-use costs the minimum bulk and
tail ESS rates across 27 parameters were 3.45 and 2.71 per second.
[Moving-grid quintic chains](PRIMARY-CHAINS.md) give the FP64 control.
The [four-way angular replay](../projection/ANGULAR-RESIDUAL.md) tests
an additional optical approximation outside the sampling run.

[Run the physical HMC schedules](RUN.md) with an isolated environment,
verified ESA data and CPU analysis.

[Sixteen physical Planck chains](PHYSICAL-HMC.md) used two fresh
physical gradients per proposal, a separate FP64 endpoint, and a
conditional foreground update. All 27 parameters passed the stated
diagnostic cuts in 512 transitions per chain.
[Separate foreground moves](CORE.md) restrict the Hamiltonian orbit to
nine whitened coordinates and keep the full joint acceptance tests.
[Host compiler memory](BUILD-LIFETIME.md) describes a paging stall
and the optional lifetime controls for the live split worker.
[One optical-depth tangent](TAU-KICK.md) drops three proposal
corrections after whitening and retains the full numerical target.
[Multiple time scales](TIMESCALE.md) reuse one physical spectrum and
its six sensitivity columns during several nuisance updates.
[Physical FP64 endpoints](ENDPOINTS.md) combine the value-only
modax solver with a packed layout for the moving radial functions.
[Six kernels on one T4](ORDERING.md) reduce the median evolution
time from 2.105 to 1.665 s for eight positions including derivatives.
[The physical T4 batch](PHYSICAL-T4.md) costs 0.429 s for eight
proposal values and 2.830 s with derivatives. The
[isolated compiler](PREBUILD.md) stages the optional ordering comparison.
[Moving output derivatives](MOVING-SAVES.md) merge disjoint time
intervals before applying their common sensitivity correction.
[Interior force probes](GRID-KICKS.md) localize a reverse trajectory
error and keep the sampler state and endpoint coordinates in FP64.
[Conditional foreground moves](CONDITIONAL.md) reuse each chain's
accepted FP64 sky for 18 nuisance parameters inside the scan.
[Two solver precisions](DOUBLE.md) describes a value-only FP64 modax
endpoint alongside the FP32 Enzyme force in the same compiled sampler.
[Unrolled sensitivity solves](STORAGE.md) reuse the final stage storage
and the response of the shared matrix.
[Seven T4 integration variants](MATRIX.md) compare physical force cost,
the optical pipeline and errors in the HMC momentum update.
The [architecture analysis](ARCHITECTURE.md) separates the equations,
numerical work, data movement and scheduling from the timings.
[Shared radial projection](SKY.md) describes the physical partition,
phase windows and CPU/GPU pipeline.
[Early hierarchy](EARLY.md) derives the reduced system, compares its
sparsity with DISCO and measures the effect on physical histories.
[Delaying the optical-depth derivative](OPTICAL-DEPTH.md) explains when a derivative
column is exactly zero and counts the work forced by the step ceiling.
[Radiation time](RADIATION.md) traces a change of integration variable
through the mode counts, projected spectra, Planck score and smooth force.
[Optical pullback](../projection/ADJOINT.md) contracts the scalar Planck
gradient before propagating the six parameter columns through the sky.

[Eight-chain Planck results](PLANCK.md) give the constraints, cost
and numerical limitations for 16,384 physical endpoint proposals.
[The affine state matrix and shared stage loop](AFFINE.md) are
opt-in changes to the generated Rodas5P kernel.
[Direct HMC](STREAM.md) and [split HMC](SPLIT.md) also compute
fresh physical derivatives inside each trajectory.

The [Tesla T4 measurements](T4.md) include synchronized times, memory,
physical sensitivities, numerical refinement and the first two-chain
Planck pilot. The [host measurements](HOST.md) include the step-ceiling comparison,
Planck scores, physical force tests and two clock implementations. See
the [switch analysis](SWITCHES.md) for the event definitions and the
discrete RSA controls.

[Direction grouping and late systems](WIDTHS.md) reports the second
T4 experiment, including synchronized physical inputs to full Planck
scores, the failed eight-row case and the single-precision control.

[FP32 results on a T4](FP32.md) identify the nested derivative
underflow, reproduce the failures and test the repaired integration.
Two seed rows still show 2.18% and 4.78% relative changes in the
smooth cosmological force for the reduced single-precision system.

[DISCO and ABCMB](DISCO.md) separates the work in the two solvers and
describes the [source and lensing changes](../projection/CHANNELS.md).

[Matched force calculations](FORCES.md) separate changes to perturbation
precision from changes to the optical projection. The protocol retains
the raw lowE table in all four scores.

[Physical batches](BATCHES.md) measures 8 to 32 distinct cosmologies
with the full Planck score. It includes the new storage layout, the
eight-row smooth gradient and the failed 16-row modax derivative call.

[Direct HMC](DIRECT.md) explains how to put BlackJAX and a fresh physical
spectrum and Jacobian at each drift inside a compiled scan while leaving
HyRex on CPU. It also describes the independent replay of SimAll decisions.
[Matched T4 trajectories](SCANS.md) report the measured warm round,
startup cost and all 32 decisions per backend.

The [multi-chain direct driver](STREAM.md) combines a full batched
modax evolution with pairwise FP64 projection, a fixed pilot metric,
and a fresh physical force at each drift. [Split HMC](SPLIT.md)
uses exact Gaussian rotations between direct modax/Enzyme kicks and
an independent, value-only FP64 evaluation at the endpoint.

The [eight-chain comparison](ENSEMBLE.md) uses the existing fixed
BlackJAX proposal and evaluates a direct spectrum at each Metropolis
endpoint. It has a separate matched replay of 384 posterior points.

## What is shared

1. The native ABCMB model supplies the species, thermal history, initial
   conditions, RSA threshold and output grid. HyRex runs on the CPU. The
   cosmologies have separate histories. The modes of a given cosmology
   read one history by row number. The input layout is
   `[value and directions, cosmology, ...]`.
2. The test in [clock.py](clock.py) connects two public modax blocks.
   The first integrates the Friedmann clock using the ABCMB five-point
   massive-neutrino quadrature. Eight test modes per row read its outputs
   and evolve a free-streaming phase and log shear decay. This has a
   quadrature and closed-form check. It tests the public graph separately
   from the full hierarchy.
3. For the full hierarchy we need an already solved HyRex table and
   different start and switch times per reader. In modax 0.9.0 the public
   graph broadcasts one time argument and builds the upstream from an ODE.
   [reader.py](reader.py) lowers a reader Block with the pinned private
   system and launch functions used in modax's sequential graph. This is
   the version-sensitive boundary. It does not integrate the background
   once per mode. Sharing a table does not by itself imply concurrent
   producer and consumer execution.
4. [hierarchy.py](hierarchy.py) expresses the 103 equations as scalar
   callbacks compatible with Numba. The fixed sparsity pattern is the
   structural union of all regimes. [check_equations.py](check_equations.py)
   compares every matrix entry with ABCMB's JAX derivative of the physical
   RHS in every regime. This specialization assumes the standard species
   and hierarchy order. Changing the equations requires updating and
   rechecking the scalar callback.

The compact representation interpolates eight fields and supplies six
constants per row. It reconstructs the densities, momenta, drag and
massive-neutrino coefficients from the same ABCMB inputs. Positive clock,
inverse conformal Hubble rate and opacity are interpolated in log space.
The round trip in [check_compact.py](check_compact.py) checks values and
all four JVPs at the knots. Between knots the interpolants can differ.
The full-table control reads 60 fields. Both versions use the same physical
state and unchanged recombination model.

## Dynamics and derivatives

For each mode, linearity gives $y'=A(t,k,p)y$ with $t=\ln a$. Rescaling
the state $z=c_k y$ and the error weights $w_k$ allows the three ABCMB
tolerance tiers to share one launch. For the reference absolute and
relative tolerances $a,r$ choose $c_k=a r_k/(r a_k)$ and $w_k=r/r_k$.
Then

$$
\frac{w_k c_k e}{a+r c_k |y|}=\frac{e}{a_k+r_k|y|}.
$$

The trial step controller uses the primal components. Enzyme propagates
four physical directions through the accepted steps. Amplitude and tilt
enter during projection. A joint evolution integrates the primal and four
directions together. The cooperative CUDA backend already propagates
these physical directions. The 6.4 to 0.68 s comparison in the modax
0.9.0 documentation for `by_forward_mode` instead measures the cost of
replacing unit input directions in a DISCO-EB reverse pass.

For a moving boundary $b(p)$ the derivative of the moving endpoint equals
the fixed-time sensitivity $S$ plus $f b_p$. Continuous state across the
switch gives

$$
S^+=S^-+(f^--f^+)b_p,\qquad
b_p=-\frac{\partial_p\tau(b,p)}{\partial_t\tau(b,p)}
\quad (k\tau=30,\ 31).
$$

The initial condition subtracts its motion and the saved fields add their
own motion. The 31 fields used for moving saves are the structural dependencies
needed to evaluate the 25 time derivatives. The continuous sensitivity does
not differentiate discrete accept/reject choices of an adaptive numerical
solver. The RSA switch remains the original first hit on the 5000-point grid.
It has zero derivative within a cell and can jump across cells.
[check_events.py](check_events.py) counts these jumps and separates the
sensitivity of the clock itself from that of the two implicit roots.

For a reverse test [sensitivity.py](sensitivity.py) combines the physical
columns of independent rows using modax's forward-mode wrapper. Apply JIT
outside the gradient. The isolated test contracts the history against a
scalar statistic at an expansion point with the exact ABCMB input JVPs
there. Displaced finite differences use freshly solved physical inputs.
[score_backends.py](score_backends.py) independently contracts the projected
six-column spectrum Jacobian with the smooth Planck score. The raw SimAll
table is included in log likelihoods and in Metropolis correction. It is
excluded from the smooth force comparisons.

## Reproduce

Use Python 3.12 on Linux, the CUDA 13 driver stack, a C++ compiler and a
checkout of this fork. Set DATA to the extracted Planck baseline directory
and WORK to a fresh writable directory. From the repository root run

```bash
ROOT=$PWD
HMC=$ROOT/research/planck/hmc
mkdir -p "$WORK"/upstream
git archive 8e9ce1faacdfb49ebbf21ad42496f6d90547746b \
    abcmb/perturbations.py abcmb/utils/fixediter_kvaerno5.py |
    tar -xf - -C "$WORK"/upstream
uv venv --python 3.12 "$WORK/env"
source "$WORK/env/bin/activate"
uv pip install -r "$HMC/modax_pe/cu13.txt" "$ROOT"
uv pip check
NV=$(python -c 'import site;print(site.getsitepackages()[0])')/nvidia
export CUDA_HOME=$NV/cu13
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$(find "$NV" -name lib -type d | paste -sd:):${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT:$ROOT/research/planck:$HMC"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$WORK"
MODAX_TARGET=cpu JAX_PLATFORMS=cpu python -m pytest -q "$HMC/modax_pe/test_contracts.py"
JAX_PLATFORMS=cpu python -m modax_pe.check_equations equations.json
(
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,clocks.mem \
        --format=csv -lms 250 > gpu_samples.csv &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" > run.log 2>&1
)
cp gpu_samples.csv out/
JAX_PLATFORMS=cpu python -m modax_pe.compare out comparison.json
```

For repeated development runs, set `ABCMB_KERNEL_CACHE_DIR` to a private
directory outside the fresh output directory. This passes the directory
to modax through `NUMBA_CACHE_DIR` at process launch, after the selected
experiment has set its defaults. The default remains separate caches.
Keep JAX execution caches per experiment. The CUDA FFI bindings can
depend on addresses in the current process. Use one writer per directory
and keep separate locations for different environment locks and GPU
architectures. Numba caches contain executable data. Use only entries
produced in your own trusted environment.

~~~bash
export ABCMB_KERNEL_CACHE_DIR="$HOME/.cache/abcmb/t4-cu13-modax090"
export NUMBA_DEBUG_CACHE=1
~~~

Record the solver revision, versions and the CUDA board. Count
`[cache] data loaded from` and `[cache] data saved to` for generated
modax kernels in each arm of the run log. Loading an index alone does
not establish a cache hit. A change to a callback or a sensitivity
layout can require new kernels. Include cache state with first-call
timings. This option does not change a time grid or tolerance.

The suite uses separate processes and saves the first call and synchronized
warm calls. Each named exit file records a subtask status. A missing run,
nonzero exit or failed trajectory must be reported. The elapsed-time budget
can skip optional controls. Compare the raw versus capped library, the
upstream fixed-iteration Kvaerno5 and standard Diffrax Kvaerno5, and
cooperative CUDA Rodas5P separately. The isolated step-ceiling experiment
copies the installed modax package into scratch, checks its source digest
and clips just the proposed step to the requested maximum. It leaves the
installed package unchanged. The capped and unmodified runs have distinct
cache paths and recorded code digests.

The two baseline methods with a matched 0.03 ceiling are named cuda and
capped. The unmodified compact solver is modax. The tight and refined
controls use 0.04 times the nominal tolerances and a 0.0075 ceiling. The
phase control permits larger early steps. The single precision control is
experimental and keeps the interface, clocks for switches and projection
in double precision. The upstream file digests are checked before loading.

The short pilot uses the in-process endpoint through
`run_tangent.py --modax compact` or the loop variant. If the step-limited
control returned valid histories for the four directions, it uses the
same capped source tree. Check the recorded kernel digest in the run
configuration. Its fixed local force builds proposals
and each candidate is corrected with the direct lensed spectra and all
three original Planck likelihoods. A short pilot validates execution only.
It cannot establish convergence or constraints.

## Shared conformal time and controlled derivatives

Run the producer separately in the environment above, from the same work directory.

```bash
MODAX_TARGET=cpu JAX_PLATFORMS=cpu python -m modax_pe.check_background clock-case
```

[shared_clock.py](shared_clock.py) takes ABCMB densities, temperature,
massive-neutrino weights and an early radiation solution as input. It uses
a Tsit5 block starting at $\ln a=-16.1$ with relative tolerance $10^{-11}$
and absolute tolerance $10^{-13}$. Each cosmology gets one 10,000-entry
clock and four variations. The original ABCMB Hermite slopes and the
Hubble, hydrogen-density and temperature inputs of HyRex are preserved.
The check repeats the post-recombination stage with the original clock
first, then with the new clock. Both produce all 200 initial states and
their varying times. The new clock remains separate from the common-input
backend comparison. That comparison always uses the original time table.

[clock_reference.py](clock_reference.py) integrates $d\tau/d\ln a$ and
its analytic variations over each output interval using Gauss-Legendre
rules of orders four and eight. It is independent of the time solvers
and shares the matter model with them. The normalization for each entry
of a value or derivative is $|x-r|/(1+|r|)$ where $r$ is the reference.
The native ABCMB Kvaerno5 clock uses absolute and relative tolerances of
$10^{-8}$. Different integrators and tolerances can change the table.
Do not interpret this check as a solver speed comparison.

The [switch timing study](SWITCHES.md) compares the first-hit rule with
continuous roots for the native and shared clocks. The diagnostic in
[rsa.py](rsa.py) isolates the jump from the discrete RSA
lookup. For a displaced pair we preserve both physical background rows.
Only the first-hit index of each mode is reset to the reference cosmology
for a second pass. Both the ODE and the output-table substitution read the
same controlled times. The report gives the change to the centered
Plik plus Commander secant, in sampling coordinates, with SimAll separate.
The held-switch calculation is absent from sampling and physical derivatives.

## Batch measurements

[scaling.py](scaling.py) measures one, four and eight different cosmologies
in addition to the common two-row comparison. The large batches use additional
physical inputs from the stored proposal fixture. The sweep starts with
the pair kernels already compiled. Its timings include the integration
and its outputs, excluding the new background assembly and projection.
The histories of the original rows are checked after batching. The
summary identifies controls skipped for insufficient time or a high
previous device memory peak. The number of simultaneous trajectories
must be distinguished from effective posterior samples per second.

The modax reader launches one thread per trajectory. The custom CUDA solver
launches a block of 128 threads per trajectory. At 200 modes per cosmology
a two-row modax launch with 32 threads per block contains 13 blocks. Driver
queries record its launch geometry, per-thread registers and local bytes,
and a theoretical maximum number of resident blocks per multiprocessor.
These are structural limits. Actual utilization and peak device memory
require separate evidence. The board's busy fraction does not measure
warp occupancy.

### Fitting joint histories in device memory

In the original capped run on a 15 GiB T4 at revision `f40761da`,
the eight-row four-direction solve failed at 18:19:34 UTC on
2026-12-28. The JAX BFC allocator could not reserve 5,317,555,968
bytes in one allocation. The two-row benchmark, the one-row and
four-row joint runs and the eight-row primal run had already succeeded.
A failure to reserve one buffer does not by itself measure the live
working set or prove fragmentation.

With `--scan-large` the eight-row joint measurement first compiles the
unrolled layout for a static allocation estimate, without executing it.
It then compiles and executes the same four physical intervals inside
a scan. A switch selects a statically specialized branch because the
RHS uses Python conditionals on the physical regime and the optional
reduced late hierarchy has different dimensions. Only the endpoint
state, accumulated observables, count and validity flags are carried
between phases. Per-phase work counters are stacked separately. This
ordering permits scratch reuse. All cosmologies and modes still advance
together within each phase. There is no subdivision of the batch or
discarded time interval.

The report includes XLA buffer estimates for both layouts and records
runtime memory independently. The comparison checks the overlapping
two physical rows and their per-mode counters. The flag has no effect
on the smaller controls or any forward-only timings. If the eight-row
execution still exhausts device memory, the sweep records a failure
in `scaling.stop` and leaves that measurement absent.

## Parallelism in the physical directions

There are three different decisions in a derivative calculation.

1. Choose the independent variables. The observed sky depends on six
   physical inputs. Only four enter the perturbations. A unit basis in
   all the raw initial states and upstream inputs would differentiate a
   much larger problem.
2. Exploit independent rows. Changing a cosmology cannot change the sky
   of another cosmology. This permits broadcasting the same four seeds
   across the batch. The calibration prior and joint posterior score
   belong outside this independence assumption.
3. Assign those columns to GPU threads. A thread can reuse the primal
   and implicit factorization for several directions, or multiple threads
   can each solve a copy of the same primal and fewer directions.

These are independent choices. The custom CUDA kernel already uses
physical columns. The 6.4 and 0.68 second numbers in the documentation
of [modax](https://github.com/lawrenceberry/modax) compare raw unit seeds
against physical seeds on a particular DISCO-EB calculation. The ratio
cannot be applied to the CUDA control here. The source for that claim is
the docstring of `by_forward_mode` in modax-solvers 0.9.0,
`modax/_solve.py`, SHA-256
`73015424c500a71f3638f60cc3198841cae133b5e4b3c1014d3333c0f14349c3`.

### What DISCO-EB uses

In [DISCO-EB](https://github.com/cosmo-sims/DISCO-EB) 2.7.0 the wrapper
in `discoeb/solver/_solver.py` already calls `by_forward_mode` with
independent rows. In `discoeb/solver/_kernel.py` the solver sets
`MAX_SENSITIVITY_STATE = 330`. Its limit on the number of directions
per thread with $n$ states is $\max(1,\lfloor330/n\rfloor-1)$.
The explicit `split_derivatives=True` option sets the limit to one.
For a 103-state ABCMB trajectory the same formula would give two.
The heuristic depends on the state size. It has no special physical
meaning for ABCMB and should be measured on each device.

| Limit | Threads per wave mode and cosmology | Trajectories for two cosmologies | 32-thread blocks | Number of primal evaluations per mode |
|---|---:|---:|---:|---:|
| All four | 1 | 400 | 13 | 1 |
| Two | 2 | 800 | 25 | 2 |
| One | 4 | 1600 | 50 | 4 |

The table counts launches for each interval. It describes available
parallelism, not a predicted speedup. Neither the size of an adaptive
step nor its acceptance depends on the tangent columns in this test.
The original thermal history is still computed once per cosmology.

### How ABCMB uses these choices

`benchmark_modax --max-directions-per-thread N` applies the same
grouping as `modax._blocks._along` to the input of the tabulated
reader. The public graph cannot take an external HyRex table with
per-mode integration intervals. The small layout adapter in
[groups.py](groups.py) passes the selected initial, upstream and
constant derivative columns to the same Enzyme solver. A short final
group duplicates its last column for padding. The adapter discards the
extra outputs, restores the physical column order and rejects a trajectory
if the copies disagree on the endpoint, saved primals or step counters.
Reported step counters count one physical solve per mode. Multiply them
by the number of copies for the repeated work.

`benchmark_modax --drop-frozen` takes a separate approach. Only the last
two phase-aligned systems are compressed. [frozen.py](frozen.py) resolves
the approximation flags and omits equations with an explicit zero gate.
The structural dependence mask identifies the inactive states that the
remaining equations still read. The adapter passes these as constants,
including their directional derivatives at entry. It reconstructs all
requested fields and preserves the full-state error norm. A model change
must pass the basis, complex-step, sparsity and reader packing tests
before this specialization is used. Neither option changes the default
sampler or the scalar equations in ABCMB.

The local contracts include nonuniform perturbation data, reordered
derivatives and deliberate failures of the copy agreement test.

```bash
MODAX_TARGET=cpu JAX_PLATFORMS=cpu JAX_ENABLE_X64=true \
    python -m pytest -q "$HMC"/modax_pe/test_*.py
```

## Precision at a matched ceiling

The first sweep compares the stock modax reader in single and double
precision for the primal. The width suite also tests `cap32` when time
permits. It repeats `capped` at the same 0.03 ceiling with four physical
directions per thread, 103 states and the same finite-difference inputs.
The modax solver arithmetic and LU factors both use float32. The native
producer, boundary translations, accumulation, spectral projection and
Planck score keep the double-precision JAX configuration. A float64
saved array does not imply float64 internal ODE operations. This control
has its own compiler caches and is excluded from the width selection
and from the actual sampling target. The [FP32 investigation](PRECISION.md)
records a failure of the joint solve, identifies a threshold and gives
commands for an opt-in algebraic change and mixed-factor control.

## End-to-end and thread layout controls

A second suite runs from a new working directory with the same
dependencies, upstream archive and external 250 ms telemetry as above.
Pass `widths` as the third argument to [suite.sh](suite.sh). Move the
telemetry file into the output directory before invoking the comparison.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" widths
JAX_PLATFORMS=cpu python -m modax_pe.compare out widths.json
```

[The width comparison](widths.sh) uses the same pinned modax code with
the 0.03 ceiling for every layout. The number of physical directions per
thread changes from four to two to one. Only the joint solves are
different. The single-value runs for those layouts are repeats. The
lowest successful warmed median at two cosmologies determines the width
for one more test that omits frozen late variables. The cost of that
test must be compared with the same width on the full hierarchy. A
timing-based selection on three trials is exploratory. The independent
direct run checks the selected layout again.

[The direct measurement](benchmark_live.py) takes two rows of 27 physical
parameters, evaluates the CPU background and recombination, evolves the
perturbations and projects lensed spectra on the GPU, then evaluates the
Planck likelihood and prior. The derivative path returns all 27 smooth
score components. The SimAll value remains in the posterior. A timed
call includes host/device transfers, finite solver status inspection
where available and device synchronization. It excludes model construction,
writing files and the separate numerical audit. The upstream evolution
does not return its step counters. Its input and output grids are read
directly from the pinned ABCMB implementation. Each method runs in a
separate process. The same machine can also have warmed compiler caches.
A first-call time is neither a pure compile time nor necessarily a cold
installation time.

Use the [live suite](live.sh) for four full endpoints on the native
clock, starting in a fresh directory. It separates the JAX and Numba
cache directories by process. The pinned ABCMB fixed iteration solver
first discovers its Jacobian structure on a concrete background batch.
This step precedes tracing, and the original Diffrax Kvaerno5 control
skips the probe. All four processes prepare the same forward background
once. The recorded setup, background preparation and probe times are
separate from the first timed call. The output folder must also include
the board trace `gpu_samples.csv`. Keep the sibling exit files for the
audit. Set a fourth argument `restart` to repeat the CUDA and modax
runs in fresh processes with their respective disk caches available.
The restart comparison reports the resident cache sizes, times and
numerical changes. It does not assign the timing change to one cache.
The protocol preserves normal OS caching and GPU driver state.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" live
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.compare_live out comparison.json
```

[The shared-clock path](clock_pipeline.py) builds the parameter dictionary
and the six physical directions once on CPU. One modax Tsit5 producer per
cosmology constructs the conformal-time table with the four active
directions, then sends it to ABCMB for CPU HyRex and visibility assembly.
The original clock remains the baseline in all three controls. The second
path on the two Rodas5P implementations varies only the clock producer.
The [pre-recombination adapter](tabulated.py) overrides just the clock
tabulation method in a local subclass. The ABCMB constructor computes
the slopes, temperature, expansion rate and today's time using its own
clipped Hermite interpolation. The original adaptive integration does
not enter the trace. The consumer reads the assembled fields through
the same table adapter as in the staged measurement. The returned step counts check the number of clock
integrations. This sequence includes a synchronization at each transfer.
It does not overlap independent CPU and GPU work. The original sampler
retains the native ABCMB clock.
