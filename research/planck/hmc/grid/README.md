# Sparse perturbation grids in differentiable Planck HMC

[Integration commit](https://github.com/irosphis/ABCMB/commit/ca678a5dd356bff4aa7513dc9e8f368ced433960) · [Measurements](measured.json) · [Force decomposition](force_split.json) · [Acceptance replay](replay.json) · [Reproduction](#reproduction)

**The two-chain Planck gradient calculation fell from 85.81 to 35.10 s
per batch on one Tesla T4.** Moving from 601 to 200 directly evolved
wavenumbers and integrating upstream changes yielded a **2.44×**
speedup over the [indexed dense baseline](../history/README.md).
This is a comparison between two versions of our research fork.
It uses real Planck data and short BlackJAX trajectories. The sparse
grid changes the numerical spectra. We kept dense sampling as the default.

![Time per cosmology by grid and batch size, with differences in Planck likelihood at the same inputs](timing.png)

## Timing at identical positions

Time in seconds, averaged over the same eight cosmologies after setup.
Per-point time divides wall time by the number of chains in a batch.

| Grid | Chains | Background | Perturbations | Spectra and lensing | Score and pullback | Batch | Per point |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original dense | 2 | 5.34 | 72.64 | 7.82 | 0.013 | **85.81** | 42.91 |
| Updated dense | 2 | 5.05 | 73.33 | 7.14 | 0.013 | **85.54** | 42.77 |
| Sparse | 2 | 5.10 | 23.92 | 6.06 | 0.012 | **35.10** | 17.55 |
| Sparse | 4 | 5.08 | 45.33 | 11.44 | 0.019 | **61.86** | 15.47 |
| Sparse | 8 | 7.04 | 95.59 | 22.85 | 0.032 | **125.51** | 15.69 |

Perturbations account for **48.71 of the 50.71 seconds saved** in the
two-chain comparison. The 3.04× speedup in that stage tracks the number
of perturbation groups, which fell from six to two.

Holding the dense grid fixed, the other integrated changes together
reduced the mean by 0.27 s (0.32%). That difference is smaller than
the spread within either set of four batches. Keeping the integrated
code and changing the grid reduced the mean from **85.54 to 35.10 s**.
The main gain comes from solving fewer modes. This experiment does
not measure any upstream change in isolation.

### From an evaluation to an HMC round

One warm evaluation computes spectra, their six derivatives and the
posterior value and smooth force for all chains in the batch. A round
starts from the stored force, makes two new evaluations and tests one
candidate per chain. The chain count measures a batch of cosmologies,
not the number of integration steps.

| Grid | Chains | Measured seconds per round | Accepted | Proposals per hour |
|---|---:|---:|---:|---:|
| Original dense | 2 | 173.60, 173.86 | 3/4 | 41.4 |
| Sparse | 2 | 71.91, 70.84 | 3/4 | 100.9 |
| Sparse | 4 | 128.55 | 2/4 | 112.0 |
| Sparse | 8 | 254.65 | 5/8 | 113.1 |

Rates extrapolate from the timed rounds. The two-chain HMC speedup was
**2.43×**. On the same eight physical points the four-chain calculation
processed 13.5% more points per second than pairs. Going from four to
eight reduced the background cost per point by 0.39 s but increased the
perturbation cost per point by 0.62 s. This left a net difference of
only 0.22 s per point. There were just two matched batches of four
and one batch of eight. A close ranking between them is uncertain.
Four chains give similar throughput with half the wait per round.

At four chains the perturbations still take 73.3% of a warm evaluation.
The score and its contraction with the Jacobian together take about
0.019 s per batch. Speeding up the sampler arithmetic or clipy alone
would have little effect. The next performance question is whether
processing several modes at a time can share more work inside the
implicit evolution without increasing the cost of storing sensitivities.

The [CPU replay](replay.json) reproduced all 20 acceptance decisions.
The largest absolute change of acceptance probability in the replay
was below $4.2\times 10^{-12}$. Removing SimAll from the endpoint
test would have flipped one of four decisions in each two-chain run.
This illustrates why it must stay in the acceptance rule. Both
two-chain runs made the same decisions, although
their trajectories differed. These few rounds cannot estimate
stationary acceptance rates, effective sample sizes or posterior shifts.

### Setup and memory

| Configuration | First calls (s) | Backend compile events (s) | Peak JAX allocation (MiB) | Peak sampled device use (MiB) |
|---|---:|---:|---:|---:|
| Original dense × 2 | 839.81 | 549.48 | 3064 | 7499 |
| Updated dense × 2 | 848.37 | 555.46 | 3160 | 7503 |
| Sparse × 2 | 699.13 | 459.37 | 2598 | 6951 |
| Sparse × 4 | 752.98 | 486.33 | 4878 | 11475 |
| Sparse × 8 | 776.89 | 445.63 | 6203 | 9511 |

First calls sum model preparation, initial gradient and metric creation
where applicable. The updated dense control only replays positions and
skips the metric. Backend events sum JAX compiler callbacks inside timed
stages and overlap the first calls. The runs share a cache. They do not
time a clean install or process startup. The measured HMC gradient stages
and matched evaluations reported zero backend compilations.

The JAX peak increased with chain count on the sparse grid. Device
memory sampled once per second peaked higher for four chains than for
eight. These measurements cannot establish that eight chains require
less memory. The eight-chain calculation splits projection into two
groups of four and retains all eight perturbation histories.

## Numerical effects at fixed coordinates

We compared ten identical 27-dimensional positions for the two-chain
runs. The four- and eight-chain comparisons used the eight substeps.
The table reports the largest absolute difference in the sum of all
three Planck log likelihoods, the range of their signed differences
and the largest relative L2 changes of a spectral derivative and of
the scaled six-component cosmological force.

| Change | Points | Max absolute log difference | Range | Spectral derivative | Force |
|---|---:|---:|---:|---:|---:|
| Original dense to updated dense | 10 | 0.001738 | 0.0009227 | 5.858e-05 | 0.000175 |
| Updated dense to sparse | 10 | 0.06605 | 0.07776 | 0.0007969 | 0.05566 |
| Original dense to sparse | 10 | 0.06506 | 0.07851 | 0.0007969 | 0.05583 |
| Sparse 2 to 4 chains | 8 | 1.049e-10 | 1.754e-10 | 3.308e-13 | 6.413e-12 |
| Sparse 2 to 8 chains | 8 | 6.821e-13 | 1.137e-12 | 3.181e-13 | 2.551e-14 |

For each spectral derivative we take the L2 norm over multipoles, then
maximize the relative error over parameter, spectrum and position.
The largest relative change from the original dense grid to the sparse
grid was in TE differentiated with respect to the cold dark matter
density. The largest absolute TE spectrum change was
$1.17\times10^{-5}\,\mu\mathrm{K}^2$ in raw $C_\ell$ units.
The change in the total log likelihood ranged from −0.06506 to +0.01345.
The largest absolute differences were 0.06535 for Plik and 0.000318
for Commander. The ten SimAll log likelihood values stayed identical.
This does not guarantee that other positions will stay in the same bins.

The dense update alone shifted the Planck log likelihood by +0.00082
to +0.00174. Switching grids on the updated code shifted it by
−0.06605 to +0.01171. This isolates the largest numerical effect to
the grid change and its associated interpolation. Switching batch
size at fixed grid changed the log likelihood by at most
$1.05\times10^{-10}$.

For now we recommend the sparse option for performance experiments
and the dense grid as a cross-check. Before using the sparse grid
for constraints, evaluate it over a broader posterior region and
the edges of the prior with the massive neutrino enabled. Independent
reference spectra and parameter comparisons are still needed.

## Why the force changes

The spectral Jacobian and the sampler force measure different things.
Let $C$ denote the lensed spectra, $J = \partial C/\partial x$ their
Jacobian with respect to the six physical cosmological parameters and
$g = \nabla_C \log \mathcal{L}_{\rm smooth}$ the likelihood score. At
matched points the prior cancels. Using 0 for the original dense run and
1 for the sparse run gives the exact identity

$$
F_1 - F_0 =
\frac{(J_1 + J_0)^T}{2}(g_1-g_0)
+ (J_1-J_0)^T\frac{g_1+g_0}{2}.
$$

We re-evaluated the scores with CPU clipy. We scaled each force component
by the corresponding proposal scale in [the target](../../target.py).
The RMS over 60 entries (ten points by six parameters) is **0.05599**
from the change in score at the new spectra, **0.000200** from the
change in the Jacobian and **0.05612** for their vector sum. RMS values
do not add. The first contribution is about **280 times** the second.
The maximum L2 change of the full 27-dimensional force in the original
whitened HMC coordinates is 0.0294. The last number uses the original
metric and the coordinate derivative at each point.

### Which data are sensitive to the change?

For fixed nuisance parameters Plik uses a quadratic log likelihood in
the spectra. Restrict $g$ to $\ell \geq 30$ to exclude Commander.
The first expression below partitions the signed change by spectrum or
multipole. The second gives the squared distance of the model predictions
in the inverse covariance of the Plik data, including cross correlations.

$$
\Delta \log \mathcal L_{\rm Plik} =
\Delta C^T (g_0+g_1)/2,
\qquad
D^2 = -\Delta C^T (g_1-g_0).
$$

[The decomposition](force_split.py) checks the first identity against
the reported likelihoods and the second using the midpoint of the two
spectra, where $D^2 = 8\log\mathcal L_{\rm mid} - 4(\log\mathcal L_0
+ \log\mathcal L_1)$. Across the ten positions $D$ ranged from 0.0326 to
0.0339. This distance describes predictions in Plik data space. It
cannot determine a shift in a posterior mean.

| Partition | RMS of the signed Plik contributions |
|---|---|
| Spectrum | TT 0.03407, TE 0.01707, EE 0.00354, BB 0 |
| Multipoles | 30–499 0.00585, 500–999 0.01190, 1000–1499 0.02722, 1500–1999 0.00449, 2000–2508 0.00388 |

Signed contributions add at each position. Different terms can cancel.
These bands refer to the response of the likelihood to the spectral
change. A multipole band alone does not identify the wavenumbers that
need refinement.

## Experimental design

We used one Colab Tesla T4 with 15,360 MiB and driver 580.82.07 for the
whole comparison. [The initial code](https://github.com/irosphis/ABCMB/commit/5ea78682947b28555d47c8b020d27df871f911d5)
was the previous research branch. The VM then applied
[the integration changes](https://github.com/irosphis/ABCMB/commit/ca678a5dd356bff4aa7513dc9e8f368ced433960)
in the same checkout. The runner saved a Git tree ID before each phase.
Separate processes ran each configuration in sequence with the same
Python environment, GPU and persistent compilation cache. Reported
throughputs exclude setup and compilation. Order, thermals and the small
number of batches limit the precision of these measurements.

All runs use the direct Einstein-Boltzmann solver in FP64, one 0.06 eV
neutrino, a flat six-parameter model, `Neff=3.046`, `TCMB0=2.7255 K`,
`YHe=0.2454006`, optical depth as the reionization input, a primordial
power law with pivot 0.05 per Mpc, radiation streaming, and lensed CMB
spectra through multipole 2508. We used `k_max=0.5` and disabled
nonlinear corrections. [The theory code](../boltzmann.py) uses the
same Schur solver, implicit differentiation and indexed writes throughout.
The [parameter mapping](../../sample.py) and [likelihood](../../target.py)
are shared. Each call includes 21 nuisance parameters and the original
Planck 2018 Plik TTTEEE, Commander TT and SimAll EE likelihoods. We
include lensing in the spectra and omit lensing reconstruction.

### What changed

We adapted Cara Giovanetti's [upstream development
stack](https://github.com/TonyZhou729/ABCMB/commit/07d8140dcc294041d7553e20e27da2eda05960fa).
The fork keeps dense sampling as its default and exposes the layout
constraint separately. The experiments retain JAX 0.8.1, Diffrax 0.7.1,
Equinox 0.13.2 and the original HyRex and LINX versions. We excluded
the dependency changes and alternate root finder in PRs 118 and 119.
These measurements apply to this integration on JAX 0.8.1.

* [112](https://github.com/TonyZhou729/ABCMB/pull/112) and
  [113](https://github.com/TonyZhou729/ABCMB/pull/113) bound the spectrum
  batch, guard the XLA indexing limit and change interpolation for the
  matter and lensing calculation. The gradient path uses at most four
  cosmologies per spectrum chunk on this grid.
* [115](https://github.com/TonyZhou729/ABCMB/pull/115) and
  [116](https://github.com/TonyZhou729/ABCMB/pull/116) provide a piecewise
  Chebyshev grid and design tools. We used the supplied
  `lcdm_act_2026_12` grid without refitting. Upstream designed these nodes
  for a massless model. The massive-neutrino test therefore matters.
* [117](https://github.com/TonyZhou729/ABCMB/pull/117) chooses uniform
  perturbation group widths. We applied it to the existing mapped
  evolution as well. All integrations still retain 500 output times.
* [120](https://github.com/TonyZhou729/ABCMB/pull/120) constrains the
  output layout. The fork's indexed writes act inside the time loop on
  the derivative history. Both can be active. This experiment does
  not isolate the cost of the layout constraint.
* [121](https://github.com/TonyZhou729/ABCMB/pull/121) removes explicit
  device placement of Bessel arrays. [122](https://github.com/TonyZhou729/ABCMB/pull/122)
  supplies a spline solver. Multi-GPU sharding was outside this test.

The original and integrated dense runs evolve 585 CMB nodes and 16
additional modes, in six groups of 101 with five padded entries discarded.
The sparse calculation evolves 184 CMB nodes and 16 additional modes,
in two groups of 100. The change in the uppermost CMB node also changes
the derived transfer grid from 2,499 to 2,496 samples. We hold the
requested physical limits fixed. Comparing the two integrated runs
includes both the new node locations and the associated interpolation.

### How the comparisons work

The control used two chains and two rounds of [BlackJAX HMC](../METHOD.md).
Each round uses two velocity Verlet steps of size 0.65 per chain. This gives
eight physical parameter points after initialization, including rejected
proposals. The initial pair is separate from warm timing. We replay those
same eight points in their original order, grouping them in pairs, fours
or one batch of eight. The analysis checks every coordinate for equality
and rejects timing groups with backend compilation. Timings synchronize
the GPU after each of background evolution, perturbations, spectral projection
including lensing, Planck evaluation, and the gradient contraction. This
adds synchronization overhead. File writes and momentum refresh are
outside that comparison.

Actual HMC trajectories are separate from the replayed points. Increasing
the batch size changes the intermediate starting positions and the frozen
metric. Timings of these trajectories include generating momenta and
acceptance decisions. The force excludes the discrete SimAll table.
Metropolis tests include its original values at both endpoints.
CPU replay uses the recorded spectra and six derivatives to reconstruct
the force, integration and accept/reject tests with NumPy and CPU clipy.
It does not compute independent reference spectra or establish convergence.

## Reproduction

Follow the [environment and data instructions](../../README.md) from
`research/planck`. For the T4, install the pinned [CUDA wheels](cuda.txt)
in the base environment with the command below. Skip the parent
guide's command for using a system CUDA installation. The experiments
share a compilation cache. Keep each output directory fresh.

```bash
python -m pip install -r hmc/grid/cuda.txt 'jax[cuda12]==0.8.1' 'ijson==3.4.0.post0'
export JAX_ENABLE_X64=true JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR="$PWD/experiment-cache"
unset CLIPY_NOJAX
here="$PWD"
git worktree add --detach "$here/old" 5ea78682947b28555d47c8b020d27df871f911d5
(
    cd "$here/old/research/planck"
    export PYTHONPATH="$here/old:$PWD:$PWD/hmc"
    python hmc/run_forces.py --data "$here/data" --indexed-saves --rounds 2 --out "$here/out/control"
)
export PYTHONPATH="$here/../..:$here:$here/hmc"
cmd=(python hmc/run_forces.py --indexed-saves --row-major --positions-from out/control)
"${cmd[@]}" --grid sparse --rounds 2 --out out/sparse
for b in 4 8; do
    "${cmd[@]}" --grid sparse --chains "$b" --rounds 1 --out "out/batch$b"
done
"${cmd[@]}" --grid dense --match-only --out out/dense
python hmc/grid/measure.py out
for label in control sparse batch4 batch8; do
    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false \
        python hmc/replay.py --data data --out "out/$label" --report "${label}_replay.json"
done
```

For optional device telemetry, sample once per second with
`nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1`
on the UTC host and save its output to `out/gpu_samples.csv`. The
measurement script filters samples by the recorded wall times of each run.
The JAX allocator peak and sampled total GPU memory measure different things.
The allocator peaks are cumulative within each process and the samples
can miss short-lived allocations.

To reproduce the force decomposition and the CPU regression suite from
the same setup, use the following commands.

```bash
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/grid/force_split.py out --include-dense
cd ../..
python -m pytest -q pytests/test_{sparse_planck,indexed_save,implicit_jvp,hierarchy_schur,linear_stages,outer_jit}.py
```

The CPU regression suite passed all 32 tests in 663.16 s. The comparison
scripts use assertions, so keep Python assertions enabled. To regenerate
the figure from the committed measurements, run
`python research/planck/hmc/grid/plot.py` at the repository root.
