# Run physical ABCMB and Planck from one checkout

[Driver](physical_run.py) · [Baseline results](PHYSICAL-HMC.md) ·
[Data and prior conventions](../reference/README.md) · [Environment](cu13.txt) ·
[Rolling scan](ROUND-PIPELINE.md) · [Alternate quadrature](COMMON-VALUE.md) ·
[Live 164-mode gradients](BAND-FORCE.md)

## Colab and recovery

[Open the Planck sampling notebook](https://colab.research.google.com/github/irosphis/ABCMB/blob/research-live-rotation/research/planck/hmc/modax_pe/ABCMB-Planck-2018.ipynb).
The initial Review setting plots historical timings without accessing Drive.
Choose a sampling profile in a GPU runtime to use the existing input ZIP
in `MyDrive/Planck-GPU`. The pinned Python driver launches on the
local disk. During the run, the notebook copies sealed block, sky and
carry files into a fresh Drive folder and reads each temporary copy
back before publishing its summary. Interrupted transfers can leave
unreferenced files. Only the committed prefix can be resumed.
The mounted filesystem can buffer writes before the Drive service
confirms them. Wait for synchronization before leaving a finished session.

For an interrupted run, select the same profile and device model and set
`RESUME` to the earlier folder name. The launcher creates a separate
output directory. It uses the sampler's normal [restart checks](continuation.py).
The profile, checkout, likelihood data and physical kernel remain fixed.
If the original run has already finished, keep its draws as one run.
A restored chain shares its prefix with the interrupted session.

### Identifying the latest usable result

| Files in the run directory | Meaning | Next operation |
|---|---|---|
| `progress.json` and no physical manifest | One or more sampling blocks have been copied | Continue on the original GPU type with the same profile |
| `physical.json` and no completion record | The full forward stream and reverse pass are available | Retry the analysis on CPU |
| `complete.json` | Sampling and analysis finished | Read the plots and estimates in `analysis` |

For a CPU retry set `RESUME` to the **original physical run**.
The notebook selects the CPU path before querying CUDA. It uses the
original source revision, verifies the block hashes and all supporting
files from the physical manifest and creates a new analysis directory.
A failed retry leaves the original directory intact. The CPU replay
installs the same pinned environment, including its CUDA packages, but
does not allocate a GPU or evaluate a new sky. An existing GPU runtime
must still be released separately. The optional release flag applies
only to successful GPU jobs started by this notebook.

For the proposed live comparison choose `live32-control` and
`live32-rotation` in separate runs. Both use the same checkout, seed,
four groups of eight, binary hydrogen step proposals, five source
fields and the passive optical-depth direction. The momenta, metric
and number of active coordinates differ. See the
[comparison design](LIVE-ROTATION.md) for the interpretation. The
`rodas32`, `binary32` and `rodas64` profiles select the numerical
revisions used for the [fixed-response measurements](BINARY-HMC.md).

The earlier notebook passed a local 48-block transfer using
[direct164](OBSERVER.md) and command preparation for the original eight
profiles. This revision adds a recovery test that corrupts a block,
repairs it, restores a sealed stream and rejects a modified metric.
The additional profiles, the revised Python recovery path and real
Drive remounts have not yet completed a runtime test. Existing
measurements used the CLI. Drive transfers can overlap the computation
and affect wall time.

## Inputs

Use a clean checkout of this fork with Python 3.12, uv, Git, Bash and
an NVIDIA device compatible with the CUDA 13 lock. The measured board
was a Tesla T4. The host must have room for the ABCMB thermal
histories, JAX compilation and the local kernel compiler. Provide
about 1 GB per 16-chain trajectory in addition to scratch, dependencies
and caches. Use a fresh work folder on persistent storage.

[Download the CLASS pilot](https://drive.google.com/file/d/1hPM-Wc7EU1aLFe6wb3XxJ9x21a2GZwIk/view)
from the research Drive with the owner's access. The same file is
included as positions.npz in the run archives. Its SHA-256 is
`88471351d35904a21029ad4a2e0a0915a3f9e327e6eb4f6a21682e544b8e58d1`.
These are 384 previous CLASS positions, used for starts and a frozen
covariance. None are appended to a reported chain. The theory and the
HMC forces are evaluated anew. To regenerate a bank, follow the
[collection instructions](ENSEMBLE.md). Use the lower-level
[suite](suite.sh) with a replacement bank.

By default the driver fetches [ESA baseline R3.00](https://pla.esac.esa.int/pla/aio/product-action?COSMOLOGY.FILE_ID=COM_Likelihood_Data-baseline_R3.00.tar.gz)
and extracts it under the work folder after checking SHA-256
`0b73171e3acc671c28184466a45485a2d1c1d93676b832abdfe688c7b04024e6`.
Pass `--archive FILE` for a local copy or `--data DIR` for a directory
containing baseline/. The three selected likelihood directories are
checked even for an existing installation. Their hashes use sorted
relative file paths, a null byte after each path and the corresponding
binary SHA-256 digests. The separate [clipy pin](cu13.txt) provides
the JAX likelihood code.

## Fresh physical gradients

The optional [live rotation](LIVE-ROTATION.md) uses one fresh Jacobian
per proposal. Its [32-chain comparison](GROUPED-HMC.md#one-fresh-derivative-per-proposal)
has a separate command and replay. The default remains velocity Verlet.

The `live164` setting uses the [banded physical derivative](BAND-FORCE.md)
at every BlackJAX drift. It requires only `positions.npz` from the
input folder. Use either command with a separate fresh work directory.
The first uses 8 chains and 512 rounds. The second uses 32 chains and
256 rounds. Both use three Verlet steps per proposal and seed 821379.

~~~bash
RUN=research/planck/hmc/modax_pe/planck2018.sh
bash "$RUN" live164 "$INPUTS" "$WORK8" --install
bash "$RUN" live164 "$INPUTS" "$WORK32" --install --chains 32 --blocks 32
~~~

For a CPU-only command check replace `--install` with `--prepare-only`.
The grouped schedule also accepts 16 chains. Each group has eight
positions. The driver measures serial and overlapped production
using the same compiled executable. Both paths return fresh physical
columns. The full-double direct driver remains available separately.

### Optional optical response

The default updates six transfer columns. With
[`--response-optics packed`](../projection/PACKED-BANDS.md), the four
directions entering the hierarchy reach the transfer operator. The two
primordial columns first enter the power integral. With
[`--response-optics sources`](LIVE-SOURCES.md) the operator additionally
forms the five moving source fields and their derivatives before
projection. Both modes return six spectral columns and refresh the
physical Jacobian at each drift. The selected operator is recorded in
the checkpoint signature. Use a fresh work directory when changing it.

~~~bash
bash "$RUN" live164 "$INPUTS" "$WORK_SOURCES" --install --chains 32 --blocks 32 \
    --passive-tau apply --thermal-rodas hydrogen --drift-queue measure \
    --response-optics sources
~~~

This example also turns on [passive-column checks](PASSIVE.md), the
[hydrogen solver](THERMAL-RODAS.md) and the
[drift queue](DRIFT-QUEUE.md). To isolate the optical response,
keep every other option unchanged, including the seed. The opt-in
operators can change floating-point summation order. Use the original
SimAll lookup in the acceptance step for every variant.

For the experimental [binary clock](THERMAL-CLOCK.md), set
`--thermal-rodas binary` instead of `--thermal-rodas hydrogen` on
either `live164` or `combined164`. Only the proposed duration of the
next hydrogen step is rounded. The live checkpoint records the number
of retained fraction bits. Never reuse a chain across these settings.

## Selectable 32-chain settings

Extract the [two sampler inputs](https://drive.google.com/file/d/1gOPZkECUhgkXLuRFhXw7SmW_y6c3cUzb/view)
into `$INPUTS`. The owner's Drive permission is required. Alternatively
use the `results` directory of the [weighted run archive](BANDED-CHAINS.md#reproduction-files).
The [launcher](planck2018.sh) checks both files via the existing driver.
It accepts a work directory, downloads and checks the ESA baseline on
first use, and writes the expanded arguments to `invocation.json`.
From the repository root run the following with a fresh `$WORK`.

~~~bash
RUN=research/planck/hmc/modax_pe/planck2018.sh
bash "$RUN" weighted164 "$INPUTS" "$WORK" --prepare-only
bash "$RUN" weighted164 "$INPUTS" "$WORK" --install
~~~

For local data add `--data "$DATA"` on both lines. Each command uses
32 chains, one physical solve per proposal, 384 rounds, seed 728391,
and the same pilot bank. Only the second command starts sampling.
Choose a new work directory for each configuration.

| Argument | ABCMB modes | High-wave time columns | Angular rule | Perturbation error |
|---|---:|---:|---|---|
| `time224` | 200 | 224 | Full | Original |
| `band200` | 200 | 120 | Compact | Original |
| `weighted164` | 164 | 120 | Compact | Source-weighted |
| `direct164` | 164 | 120 | Compact | Source-weighted, ordinary step ceiling, five fields |
| `combined164` | 164 | 120 | Compact | Source-weighted, growth cap, five fields |

These choices preserve the original ABCMB equations and full Planck
data vector. All five are mixed-precision research settings. None
is an all-FP64 reference. The [matched runs](BANDED-CHAINS.md) give
sampling rates, parameter constraints and the residuals against
CLASS. The generated sampler arguments matched the three archived
launches after normalizing the local path to the verified bank.

Select `direct164` to store the same five physical fields as `combined164`
while retaining the time-step rule of `weighted164`. In the
[paired device replay](GROWTH-GUARD.md) the observer alone reduced
the mean device time for 16 models from 343.28 to 303.56 ms. Its
centered RMS change in log likelihood was 0.000144 over 1,152 inputs.
This replay predates the end-to-end preset. Its sampling rate has
not been measured. Use a fresh work directory and the default Kvaerno3
chemistry. Both five-field profiles load the same isolated source
overlay. Only `combined164` tags the early phase for the growth cap.

~~~bash
bash "$RUN" direct164 "$INPUTS" "$WORK" --prepare-only
bash "$RUN" direct164 "$INPUTS" "$WORK" --install
~~~

Select `combined164` for a [guarded early interval and five saved
fields](GROWTH-GUARD.md). It uses the same two input files, proposal,
chain layout and original SimAll acceptance test as `weighted164`.
The driver builds a different marked modax source copy. Use a fresh
work directory so the CUDA stages match that copy. Only the
acceptance solve uses this option. A physical-gradient run has its
own [separate profile](BAND-FORCE.md).

With `combined164` only, add `--thermal-rodas` to use the
[experimental FP64 chemistry solver](THERMAL-RODAS.md) for the
physical endpoint and radial reference. Add the argument `hydrogen`
to this flag to preserve Kvaerno3 during helium recombination.
The default without this flag is Kvaerno3 for all species.
The optional `--thermal-rodas binary` is a separate value-only
[step controller experiment](THERMAL-CLOCK.md). Its population and
posterior checks are pending.
This switch changes the numerical history and the recorded target
label. Keep the results separate for comparisons. See the
[matched posterior runs and reverse-path checks](INFERENCE.md).

## Commands

From the repository root, set the paths to the downloaded pilot and
an unused work directory. The first command verifies the inputs and
writes the underlying sampler and analysis arguments. It does not
allocate a GPU or install software. The second command reuses the
verified data, installs the lock into a local environment, starts
board monitoring, samples, runs the reverse block and launches
the CPU analysis.

~~~bash
DRIVER="$PWD/research/planck/hmc/modax_pe/physical_run.py"
BANK="$HOME/ABCMB-CLASS-pilot-384.npz"
WORK="$HOME/abcmb-two"
python "$DRIVER" two "$WORK" --positions "$BANK" --prepare-only
python "$DRIVER" two "$WORK" --positions "$BANK" --install
~~~

Use `--device 0` for the first physical nvidia-smi board. The driver
selects its UUID for CUDA. If the lock is already installed in the
active Python environment, omit `--install`. The default is 64 blocks
of eight rounds. For short commissioning, `--blocks 1` runs the
physical transition and reverse check. Fewer than three blocks skip
statistical analysis. A small demonstration cannot support posterior
constraints. The suite gives the sampler a 34,200 second limit per
allocation. See [checkpoint recovery](STREAM.md) for using
`--resume-from /prior/out/stream` and a new **total** number of blocks
in another work directory with the same source, options and initial
state. Choose a different `--seed` for an independent repeat.

To compare against CLASS, append both optional arguments to the
sampling command. The first names the interpreter in the
[separately installed Cobaya environment](../reference/README.md).
It rescores the stored skies independently of JAX. The second names
the shared stem of class.npz and class.json in the results package.
It adds independent-chain comparisons and an overlay to the plots.
Neither option recomputes the [matched numerical shifts](../reference/PHYSICAL-PAIRS.md).

~~~bash
--cpu-python "$HOME/cobaya/bin/python" --reference "$RESULTS/reference/class"
~~~

## Wider production batches

The [response population](POPULATION.md) supports `--chains 32` with a verified
derivative bank. Use `--wide-endpoint` to evolve sixteen cosmologies at once.
A second independent group restores CPU prefetch in this configuration.

## Presets

All use full Plik TTTEEE, Commander TT, original SimAll EE, a flat
six-parameter LCDM model with uniform h, three calibrations and
18 foreground amplitudes. Spectra include lensing with a linear
matter calculation. No lensing reconstruction likelihood is enabled.
All split runs use fresh mixed-precision derivatives at internal
positions, a separate FP64 physical endpoint and a conditional
foreground transition. The direct run uses FP64 evolution and
projection throughout. Each proposal table row counts one chain.

| Name | Chains | Physical gradient solves | Inner score evaluations | Value-only solves | Angle or Verlet step |
| --- | ---: | ---: | ---: | ---: | ---: |
| two | 16 | 2 | 2 | 1 | 0.58 |
| one | 16 | 1 | 1 | 1 | 1.16 |
| nested | 16 | 1 | 4 | 1 | 1.16 |
| optimized | 16 | 1 | 4 | 1 | 1.16 |
| core | 16 | 1 | 1 | 1 | $\pi/2$ |
| optical | 16 | 1 partial | 1 | 1 | $\pi/2$ |
| response | 16 | 0 | 0 | 1 | $\pi/2$ |
| direct | 8 | 3 | 3 | 0 | 0.40 |

With two endpoint groups and `--pipeline-rounds apply`, the optional
[checkpoint preview](ROUND-PIPELINE.md#keep-the-producer-busy-across-checkpoint-writes)
can start the next thermal pair group before writing a checkpoint.
Use `--pipeline-blocks apply` for production or `--pipeline-blocks measure`
for interleaved timings.

For live split trajectories on a small host, add
[`--bounded-build`](BUILD-LIFETIME.md) to retain compiled CPU pairs
and release pilot and preflight caches before compiling the scan.
Use an isolated worker because the cache operations are process-wide.
The direct and response presets have different build schedules.

For a [matched live-gradient run](LIVE-GRADIENTS.md), use the
`optimized` preset with `--endpoint-sky ordered-combined`,
`--adaptive-followers --sweep-limber --passive-tau apply --bounded-build`.
It uses four physical ODE directions at every slow midpoint.

The [nested path](TIMESCALE.md) reuses one spectral Jacobian.
The optimized, core and response presets use the [three internal integration
changes](ORDERING.md). The [core orbit](CORE.md) moves nine
whitened coordinates, with the conditional move covering the
other 18. The [optical preset](TAU-KICK.md) retains the full metric
pilot and a single optical-depth tangent in a kick, with amplitude
and tilt added in the projection. The first three whitened coordinates
rotate with no residual force. The [response preset](PILOT-RESPONSE.md)
reuses a fixed physical derivative from the pilot in both endpoint kicks.
The first kick uses the retained force. One score pullback is needed
for the proposed sky, plus a refresh on the retained sky after foreground MH.
It does not evaluate a new physical derivative during production.
[Verlet](STREAM.md) caches the accepted sky and physical
derivatives for the foreground force refresh. Each run starts from
its own seed. Changing the schedule or numerical solver can change
both the floating-point trajectory and the random streams. Use the
exact solver revision and invocation in each raw archive for historical
comparisons.

The work directory contains invocation.json, the 250 ms board trace,
the sealed histories under out/stream and CPU results under analysis/.
Inspect decisions.json, reverse.json, performance.json, direct.json,
the 27-column parameter records with transition metadata and the
corner plots before using a chain. The analysis labels diagnostic
plots when the largest joint rank R-hat exceeds 1.01, either minimum
ESS is below 400 or the reverse SimAll values disagree. Check the
numerical reference separately.

## Foreground transition

All presets draw 512 Gaussian candidates conditional on the retained
sky. Add [`--multiple-try`](MULTIPLE-TRY.md) to select from the admissible
pool by weight and apply the reverse proposal correction. This choice
is independent of the force preset. Restart with the original policy
and the same source tree to preserve the transition and RNG contract.

## Reusing the fixed response

The `response` preset accepts an optional [derivative bank](PILOT-BANK.md)
and its expected SHA-256. It must refer to exactly the same 16 initial
cosmologies, parameter order, physical pilot and prior conventions.
For example, after a response run with a fresh physical derivative solve,

```bash
python -m modax_pe.pilot_bank "$FIRST/out/stream" pilot.npz
# Set PIN to the printed digest and choose a fresh work directory.
python -m modax_pe.physical_run response "$WORK" --positions "$POSITIONS" \
    --data "$DATA" --pilot-bank pilot.npz --bank-sha256 "$PIN" --install
```

The continuation signature binds the bank contents, even when the
path changes. A different seed starts an independent experiment.
The recorded production clock excludes the earlier production of this
file. Report the pilot cost separately for a first analysis.

The optional `--endpoint-sky` flag selects a [moving FP64 radial
algorithm](../projection/RECIPROCALS.md). The default is `packed`.
The selection enters the continuation signature and cannot be changed
partway through a run. For a driver test, add `--prepare-only` to verify
the data and view the command before invoking CUDA.

## Physical 32-chain schedules

Use the same verified pilot for the 32 starts and the 16 response anchors.
The following Bash array selects two independent endpoint groups on one
GPU. The [rolling schedule](ROUND-PIPELINE.md) stages the next host
background across round boundaries. Keep one work directory per command.

~~~bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_CLIENT_MEM_FRACTION=0.90
common=(--positions "$POSITIONS" --data "$DATA" --pilot-bank pilot.npz
        --bank-sha256 "$PIN" --chains 32 --blocks 48 --seed 728391
        --linear-response --wide-endpoint --pipeline-rounds apply
        --endpoint-sky ordered-combined)

python -m modax_pe.physical_run response "$WORK/moving" "${common[@]}" --install
python -m modax_pe.physical_run response "$WORK/pool" "${common[@]}" --install --multiple-try
~~~

The first two commands use a Metropolis correction with the original
moving FP64 integral. The second changes only the [foreground transition](MULTIPLE-TRY.md).
Both include all three Planck likelihoods and no reconstruction. For
independent repeats, vary the seed. Runs with the shared seed are intended
for paired comparisons.

The following [precision trials](PRECISION-CHAINS.md) target different
finite quadratures or arithmetic. Keep draws, checks and plots separate.
The first run keeps FP64 tables, the second stores them in FP32 and the
last two also change the precision of the perturbation equations.

~~~bash
python -m modax_pe.physical_run response "$WORK/rescaled" "${common[@]}" --install --common-grid
python -m modax_pe.physical_run response "$WORK/compact" "${common[@]}" --install --common-grid --single-tables
for precision in dss sss; do
  python -m modax_pe.physical_run response "$WORK/$precision" "${common[@]}" --install \
    --common-grid --single-tables --phase-precision "$precision"
done
~~~

### Batched quintic projection and the CPU producer

The [batched lensing run](BATCHED-CHAINS.md) used the following options.
Use the same positions, response bank and digest as above. These runs
use the affine physical response for proposals. Every endpoint has
a fresh ABCMB spectrum, the original lowE table and an MH decision.

~~~bash
batch=(--positions "$POSITIONS" --data "$DATA" --pilot-bank pilot.npz
       --bank-sha256 "$PIN" --chains 32 --blocks 48 --seed 728391
       --linear-response --wide-endpoint --pipeline-rounds apply
       --endpoint-sky ordered-offset-batch --primary-spline quintic
       --multiple-try --common-grid --single-tables --phase-precision sss)

python -m modax_pe.physical_run response "$WORK/offset" "${batch[@]}" --install
python -m modax_pe.physical_run response "$WORK/opacity" "${batch[@]}" --panel-opacity --install

joint=(--panel-opacity --thermal-lu --thermal-batches --fp32-source-products --time-panels)
python -m modax_pe.physical_run response "$WORK/combined" "${batch[@]}" "${joint[@]}" --install
python -m modax_pe.physical_run response "$WORK/frame" "${batch[@]}" "${joint[@]}" --warm-frame 64 --install
~~~

Run only the desired command after defining the input arrays. The
last two recorded runs used [three privately prebuilt kernels](PREBUILD.md)
with a separate offline build charge. A fresh run can also compile
them in the job. Keep the CUDA target, solver revision and precision
matched if reusing a cache. Each chain still receives one physical
solve per round.

These options separate the calculation of the background, the optical
integral and the HMC proposal. Keep a new work directory per experiment.

* `--panel-opacity` selects [Saha panels and opacity cells](THERMAL-VALUES.md)
  and retains the original expansion clock.
* `--thermal-lu` selects the [inline FP64 linear solves](THERMAL-LU.md)
  inside HyRex. It can be used alone or with `--panel-opacity`.
  These switches require a shared-grid endpoint and a verified bank.
  Neither flag changes the pilot used by the orbit.
* `--thermal-batches` lets two CPU threads prepare eight histories
  apiece in each group of sixteen. It uses [parallel Hermite output](THERMAL-SAVES.md)
  with `--panel-opacity --thermal-lu`. The 32 positions still have
  independent backgrounds and the same two-buffer interface.
* `--fp32-source-products` activates [four separate high-wave FP32
  products](../projection/SOURCE-PRODUCT.md). Use it with
  `--common-grid --single-tables`. ODE arithmetic and the fallback
  projection retain their original settings.
* `--time-panels` applies the [224-column time projection](../projection/TIME-PANELS.md)
  before the high-wave products. This extra approximation requires
  `--fp32-source-products`. It has its own restart signature and can
  be tested separately from a change in sampler.
* `--lens-residual 1.0` or `--lens-residual 0.125` uses the
  [batched lensing change](../projection/ANGULAR-RESIDUAL.md) with
  complete or tapered angular support. None of the four sampler
  commands above enables this option.
* `--foreground-means` with `--multiple-try` saves the [weighted
  foreground means](FOREGROUND-MEANS.md) as `fg_mean` alongside
  every forward transition. It leaves the acceptance formula intact.
  The 32-chain timing runs predate this logging option.
* `--warm-frame 64` fits a [fixed active HMC frame](ACTIVE-FRAME.md)
  from the first 64 discarded rounds in this 384-round example.
  It requires rolling groups without cross-block previews.
* `--pipeline-blocks measure` uses the [paired scheduling diagnostic](ROUND-PIPELINE.md).
  Use `--pipeline-blocks apply` to prefetch across every eligible boundary.

Replace `--install` with `--prepare-only` to inspect the generated
arguments without launching a GPU run. The timing and precision reports
apply to their own named configurations only.

### Compact projection profiles

Use the same verified `pilot.npz`, `PIN`, input positions and data as
in the 32-chain example above. These options are specific to the research
branch. Do not add `--time-panels` or `--lens-residual` to this command.

~~~bash
python -m modax_pe.physical_run response "$WORK/disco" --install \
  --positions "$POSITIONS" --data "$DATA" --pilot-bank pilot.npz \
  --bank-sha256 "$PIN" --chains 32 --blocks 48 --seed 728391 \
  --linear-response --wide-endpoint --pipeline-rounds apply \
  --multiple-try --phase-precision sss --panel-opacity --thermal-lu \
  --thermal-batches --warm-frame 64 --projection-profile disco
~~~

The [two profiles](../projection/COMPACT.md) select the shared FP32
tables, quintic Cl interpolation, single-precision source products
and compact angular transform. `--projection-profile compact` uses
the 224-column upper-wave operator. `--projection-profile disco`
uses the band and 120-column operator. Both preserve the original
moving-grid fallback and the supplied ABCMB force bank. The name
selects an optical resolution policy and leaves the ABCMB equations
in place. Use separate work directories.

To test the [source-weighted controller](EVOLUTION-BUDGET.md) on
the same data, replace `--projection-profile disco` by
`--evolution-profile weighted200` or `--evolution-profile weighted164`.
The latter selects 148 CMB nodes plus 16 matter modes. Both select the
banded projection and SSS and keep the original step ceiling. The
recorded source weights, interpolation matrix, phase policy and mode
counts are part of the checkpoint contract.

For matched endpoint tests, follow [the primary replay](PRIMARY-REPLAY.md#commands).
Run `suite.sh` in four clean directories, replacing `--primary-replay`
with one of `--compact-replay`, `--ray-replay`, `--controller-replay` or `--mode-replay` in
each. Run `modax_pe.primary_report` with the same reference files and
`reference.verify_saved` in the CPU environment. After extracting the
four archives into A, B, C and D, run the following in the HMC environment.

~~~bash
python -m modax_pe.optics_record optics-t4.json A B C D
python -m modax_pe.optics_figure optics-t4.json timing
python -m modax_pe.optics_bridge "$PAIRED" "$TIGHT" optical-resolution.json \
  band=B/out/regimes weighted=C/out/regimes weighted164=D/out/regimes
~~~

The bridge uses the original and tighter CLASS scores on the same
1,152 physical inputs. Extract all pieces of each replay into the
same directory before use. The original CLASS chains retain their
own numerical settings throughout.

### Comparing the 32-chain runs

For a full numerical comparison, extract the fitted full-angle
control, the banded 200-mode run and the banded weighted164 run.
Use directories `FRAME`, `BAND` and `WEIGHTED`. Each directory
should contain `out/stream`, `run` and `results` as packaged by
the experiment. The reporting code also accepts live experiment
directories with `cuda/runtime`, `cuda/out` and `analysis`.

~~~bash
python -m modax_pe.optics_chains banded-chains.json FRAME BAND WEIGHTED
python -m modax_pe.optics_pages banded-chains.json optical-resolution.json pages
pdfunite pages/costs.pdf timing.pdf \
  WEIGHTED/results/analysis/ABCMB-split-vs-class.pdf \
  pages/attribution.pdf ABCMB-Planck-GPU.pdf
~~~

To recompute the original CLASS reference on retained positions,
use the isolated CPU environment. The output directory can be
new or contain completed groups from the same run and resolution.
The script verifies saved rows, scores and input spectra before reuse.

~~~bash
python -m reference.paired_optics BAND/out/stream "$DATA" class-base \
  --level base --workers 3
~~~

This selects one full round every eight after warmup, 36 rounds
of 32 chains. Changing the input run or the CLASS resolution
requires a new output directory.

### Physical gradients at every drift

For fresh physical spectrum derivatives at **every** drift, run the
eight-chain control with the [two-sky angular operator](../projection/ANGULAR-BATCH.md).

~~~bash
python -m modax_pe.physical_run direct "$WORK/direct" --install \
  --positions "$POSITIONS" --data "$DATA" --endpoint-sky ordered-grouped \
  --blocks 64 --seed 821379
~~~

The memory fraction controls the allocator's configured budget.
Measure actual allocator peaks and sampled device usage for each build.
The memory and timing measurements in the reports refer to the linked
revisions. New builds can allocate differently even when the input arrays
and posterior decisions agree.

The [32-row ODE layout](WARP.md) accepts 64 live chains with
`--endpoint-rows 32`, a verified response bank and a moving FP64 sky.
The host and optical functions still operate on pairs. The optional
`spin-combined` and `spin-grouped` layouts combine the support check
with full angular lensing. The default launch and sky are unchanged.

For an alternate pre-lensing numerical target use
[`--primary-spline quintic` or `--primary-spline weighted`](../projection/MULTIPOLES.md)
with `--endpoint-sky ordered-combined` (or the other grouped or spin
combined variants). These select quintic interpolation of Cl and Dl,
respectively. Preserve the default cubic baseline when comparing
samplers. The sparse solve and the angular quadrature are unchanged.

## Optional FP64 lensing recurrence

To evaluate the full moving grid with the [short-span attenuation
recurrence](../projection/ATTENUATION.md), pass
`--endpoint-sky ordered-offset`. The `spin-offset` variant also skips
exactly zero polarization terms. The same flag selects the joint
spectral kernel in the `direct` preset. For a moving FP64 experiment
with the [fifth-degree primary interpolation](../projection/MULTIPOLES.md),
add `--primary-spline quintic`. The interpolation choice changes the
numerical target. Keep its chains in a separate output directory.

### Recovering a completed run after a plotting failure

The driver sets `MPLBACKEND=Agg` for its isolated child processes. A
notebook can export an inline backend that the pinned environment cannot
import, even before the plotting code calls `matplotlib.use`.

For an older run with a successful sampler exit, first verify the expected
block count, all block and sky files, and the reverse pass. From the work
directory, use the same Python environment and `PYTHONPATH` as the run.
Replay only the analysis, appending the original reference argument if
one was supplied.

```bash
MPLBACKEND=Agg JAX_ENABLE_X64=true JAX_PLATFORMS=cpu MODAX_TARGET=cpu \
  python -m modax_pe.stream_analysis out analysis
```

Keep the original log and exit codes. An analysis replay cannot complete
a missing sampler block.
