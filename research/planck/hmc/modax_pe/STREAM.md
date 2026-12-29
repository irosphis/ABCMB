# Several direct HMC chains in one compiled block

[Physical batches](BATCHES.md) · [Hamiltonian map](DIRECT.md) ·
[Proposal and reverse check](INTERIOR.md) · [Host measurements](stream-host.json)

The optional `--column-pullback` path forms
$g_x = \partial_x \log p + J_C^T \partial_C \log p$
directly from the six physical columns per chain. Only the coordinate
transform and its log Jacobian go through a VJP. The default
`modax.by_forward_mode` wrapper stays available. Both paths have the
same exact lowE value in the acceptance test, with an optional one-bin
secant in the force. The tests compare complete scan states and proposals
with and without the secant, including log determinants and a non-diagonal
metric. The disk replay also covers both paths. This change addresses
temporary storage in the differentiated graph. It leaves the number of
physical integrations unchanged.

This experiment combines wave parallelism across independent cosmologies
with fresh physical derivatives at every drift. The [driver](run_stream.py)
uses 27 sampled coordinates. It evaluates lensed spectra for Plik TTTEEE,
Commander TT and raw SimAll EE. Reconstruction stays off. The
[fixed expansion run](ENSEMBLE.md) has a different transition kernel
and a different number of physical evaluations per proposal.

## Restarting a long allocation

Both direct and split drivers [seal each block](continuation.py)
after synchronizing. The history stores the compact retained positions,
all trial positions, first-orbit skies and an immutable copy of the
carry including the RNG key, density, parts and force. File digests enter
the atomic summary only after the corresponding files exist. To continue
in a **new** experiment directory, append
`--resume-from /old/out/stream` to the same command. Keep the former
`out/gpu_samples.csv` beside the stream directory. The requested
`--blocks` is the new total, including recovered blocks.

Recovery reconstructs the physical initial evaluation, checks the
numerical configuration and solver build, initial arrays and metric,
pilot and data file contents, packages and board class. It verifies
all imported block digests, position and component consistency and the
random key obtained by advancing the original seed. It never loads
serialized Python objects. An untransferred final block may be replayed.
Corrupt transferred files fail validation. When the forward pass finished
and the reverse check was interrupted, the last block is rerun from the
preceding checkpoint. The fresh reverse check uses the same compiled
executable as the final forward block. Only prefixes with at least
one retained block and a fresh last block are eligible.

The analysis uses the elapsed interval from the first allocation,
including downtime, for session throughput. It also reports the sum of
timed production blocks and the count of previous missing board traces.
A resumed invocation pays its own compilation cost. The setup and
compilation fields in that case refer to the last process. The
[CPU regression](test_stream.py) compares the uninterrupted and resumed
state, RNG, proposal, sky, accept/reject history and reverse replay
exactly, and rejects a step-size change or damaged trace.

## Independent choices of hierarchy and ordering

Both drivers accept `--early-system` after the sampler options to use
the [100-state early subsystem](EARLY.md) with either a coloured or a
direct matrix. The coupled stage loop always requires that subsystem.
The optional [directed ordering](DIRECTED.md) is a build flag. Place
`--directed` after the other build flags and before `--chains`. Without
this flag the original modax permutation is used. Record these choices
when matching runs since the elimination order can affect roundoff.

## Work at each drift

1. A single host callback receives the first six physical coordinates of
   every row. It invokes the two-row compiled ABCMB background and HyRex
   calculation once per pair. All four physical directions are live.
   The host stacks the pair outputs and sends two buffers to the GPU.
   The callback computes new histories at each drift.
2. [stream.py](stream.py) assembles the original packed inputs. A modax
   and Enzyme solve advances the full set of cosmologies together. The
   reader uses one tangent per thread, reduced late states, a phase scan
   and optional [wave tiles](TILES.md). Each physical mode must cover
   500 time samples. Failed modes invalidate the calculation.
3. A device loop takes successive pairs of histories, reconstructs the
   output tables and evaluates the moving FP64 projection including
   lensing. It retains the six spectral derivatives, including amplitude
   and tilt. This bounds the simultaneous projection workspace without
   discarding intermediate physics. There are no host calls in the
   projection loop.
4. The [independent row rule](bridge.py) contracts these six columns
   with the supplied spectral derivatives. JAX also differentiates the
   foreground, calibration, priors and coordinate Jacobian. The optional
   SimAll secant changes only the force. All accept/reject ratios include
   the original SimAll table. Random momenta and uniforms are independent
   for each row. No parameter of one chain enters another chain's target.

At eight chains one callback returns 64,828,096 bytes. Three drifts
require 194,484,288 bytes of returned data per round and 24 fresh
physical solves. The sizes omit launch overhead and the small inputs.

## Full-precision execution choices

The direct and split drivers now use the same [geometry builder](stream.py).
With the direct driver, `--endpoint-sky linear` factors the [source and
spline operators](../projection/CHANNELS.md). The optional `paired` choice
also replaces the tail evaluations with the [adjacent-order table](../projection/DEBYE.md).
Each applies throughout the pilot, trajectory, acceptance calculation
and reverse run. Both keep the moving grid, original wave range, all
angles in FP64 and the original six spectral columns. The `packed` variant uses the same coefficients as `paired` in tiles.
Both direct and split drivers support `--merge-saves` for differentiating
the moving outputs once after joining intervals.
The [endpoint measurements](ENDPOINTS.md) include both effects.
The paired table adds a small approximation to the Debye expression. The reference
choice remains `native`. The shared, rescaled quadrature and the
reduced-angle proposal have no role in this direct driver.

The optional [two-response angular derivative](../projection/RESPONSE.md)
uses `--angular-response`. It changes the contraction order in the
full lensing derivative, independently of the selected moving grid.

Two independent switches control host work. `--host-workers 2` schedules
two independent HyRex pairs concurrently. `--atomic-rates` enables
[direct cell lookup](../atomic_rates.py) for the pinned uniform HyRex
rate tables. Neither option reuses a thermal history from an earlier
position. The callback size stays unchanged. The saved run summary and
performance report record these choices.

## Fixed metric before sampling

Use the [384-row fixture](ENSEMBLE.md) from a separate realization.
Use the first rows as starts and reserve the first eight rows from
the covariance estimate for all tested chain counts. Use the remaining
376 points to compute the sample covariance in transformed coordinates
$q$. Coordinates include a logit on bounded parameters and the
[amplitude shear](../AMPLITUDE.md) with unit determinant. The fixed
per-row shifts $q_i$ reproduce the inputs exactly at $z_i=0$.

Let $R$ be the symmetric positive square root of this covariance.
At each initial position use a direct calculation of the spectrum and
the six physical columns to form the local expansion
$C_i(x_i+\Delta x)=C_i+J_i\Delta x$ for constructing the metric only.
Use the smooth likelihood, prior and log Jacobian to measure local
negative curvature in $q_i+Ru$. The [metric code](pilot_metric.py)
uses centered differences of the gradient at $u=\pm0.002 e_j$.
Symmetrize each estimate and write the mean as
$H=U\operatorname{diag}(\lambda)U^T$. Set

$$
B=RU\operatorname{diag}\left(\max(1,\lambda_j)^{-1/2}\right)U^T,
\qquad q=q_i+Bz.
$$

This shortens directions where local curvature is steeper than the
empirical variance suggests. The transformation stays fixed before
drawing any momenta. Its log determinant is constant and cancels
in Metropolis ratios. During the chain every force and endpoint uses
a direct physical solution. This metric construction does not require
second derivatives of the physical solver.

## Host checks before the device run

The host test used the prepared sparse ABCMB model and the first
eight rows. With an outer CPU scan over the native background the
largest relative L2 difference among 132 leaves was $5.79\times10^{-7}$
or less. Preserving the compiled two-row program and stacking its
outputs inside the callback made all 8,103,512 leaf values identical
to the independent pairs. The following CPU test of the device input
assembly preserved the initial states, starts, switches and all sample
times exactly. In the coefficient table 18,218 entries differed,
with maximum absolute change 0.01171875. The relative L2 difference
over the whole table was $3.75\times10^{-23}$ or less. The fields have
different scales, so that ratio cannot bound the error in the spectra.

Using the saved eight-row T4 spectra and columns from the wide test,
the largest eigenvalue of any initial local curvature estimate fell
from 57.71 to 3.87. At the same eight rows the RMS force component
including the secant went from 1.79 to 0.98. These are in-sample
geometry measurements. They do not establish a stable step size or
a posterior mixing rate.

## Run

Use a new directory and the data, package and telemetry setup in
[DIRECT.md](DIRECT.md). Use a fresh process for each ODE precision.
The default `--ode-precision double` uses FP64. The options `single`
and `factors` are diagnostics, affecting both the proposal and the
numerical endpoint. The first uses FP32 integration and factorization
with the [rearranged denominators](PRECISION.md). The second uses
FP32 factors with FP64 integration. Neither changes the FP64 host,
projection, scoring or HMC arithmetic.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" stream "$WORK/positions.npz" \
    --chains 8 --steps 3 --dt .40 --block 8 --blocks 4 --wave-tiles 1 --lowe-secant
cp gpu_samples.csv out/
```

That example is a 32-round check. To reproduce a measurement, use the
exact block count, precision, tile count, step size and force policy
in its summary. Each complete block records every substep's inputs,
force and four scores, the actual momenta and uniforms' keys, all
retained coordinates, rejections and a restart state. The large
spectra are copied to disk only for the first trajectory in each
block, at all drifts and for every chain. The final block runs again
from negated endpoint momenta to measure numerical reversibility.

In the CPU reference environment run

```bash
CLIPY_NOJAX=1 python "$HMC/reference/verify_saved.py" "$DATA" cobaya.json \
    out/stream/{columns_*,initial,sky_*,backward_sky}.npz
```

In the x64 JAX environment run

```bash
export PYTHONPATH="$HMC/reference:$HMC:$HMC/..:$HMC/../../.."
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.stream_analysis out analysis
```

Optional final arguments are file stems of independent reference
summaries with the associated sample arrays. The [analysis](stream_analysis.py)
replays all decisions and drifts using saved forces, checks the
checkpoint and selected skies, discards the first quarter of each
chain and reports rank diagnostics, effective sample sizes, Monte
Carlo errors, quantiles and correlations. It exports all 27 parameters
and a six-dimensional corner plot. A short run, an experimental
precision or poor joint mixing requires a separate qualification.

For each independent control, [limits.py](../reference/limits.py)
reports Monte Carlo uncertainty of the median and both ends of the
central 68% and 95% intervals for all six cosmological coordinates.
It estimates ESS on split-chain indicators of draws below the
quantile. Following [Vehtari et al.](https://arxiv.org/abs/1903.08008)
it maps a central one-standard-deviation beta interval for the rank
back through the empirical quantile function. Half the resulting
width estimates the Monte Carlo error. Errors of independent runs
combine in quadrature. The 30 differences are correlated and should
be interpreted together with the joint diagnostics and the
fixed-position numerical comparisons.

```bash
python -m reference.limits analysis/direct controls/class analysis/class-limits.json
```
