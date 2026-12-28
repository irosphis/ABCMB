# Saving low moments during the ABCMB perturbation solve

[Measurements](measurements.json) · [CPU decision replay](replay.json) · [Adaptive step counts](steps.json) · [Source](https://github.com/irosphis/ABCMB/commit/1e941188bc374811cdce1bdddab6fc8bdd4c85ae)

**Saving 25 of 103 components cut the JAX peak through the first
perturbation solve by 54.9%. It did not speed up the two-chain Planck
gradient.** Use `compact_history=True` for the built-in scalar species
or pass `--compact-history` to the HMC driver. The default stays off.

The control and packed runs used one Tesla T4 with 15,360 MiB,
driver 580.82.07, JAX 0.8.1 and BlackJAX 1.3. Both evaluated the same
six cosmological and 21 nuisance parameters. They used the same
200-mode grid, 2,496 transfer modes, lensed TT, EE, BB and TE through
multipole 2,508, and full Planck 2018 Plik TTTEEE, Commander TT and
SimAll EE without a reconstruction likelihood. Each gradient includes
all six spectral derivatives. The two chains share a batch.

| Synchronized time in seconds | Full | Packed |
|---|---:|---:|
| Mean background | 4.789 | 4.983 |
| Mean perturbations | 21.022 | 21.069 |
| Mean spectra and lensing | 5.940 | 5.923 |
| Mean likelihood and contraction | 0.0123 | 0.0124 |
| Mean complete gradient per pair | 31.763 | 31.987 |
| Range across four matched pairs | 31.47–32.29 | 31.58–32.50 |
| One HMC round including two new gradients | 65.350 | 64.779 |
| First calls, including metric | 731.23 | 630.51 |
| Backend compiler events within the run | 498.29 | 397.89 |

The 0.7% higher warm time is within the observed variation. A
single HMC round and four fixed pairs cannot estimate long-run sampling
efficiency. The two seeds and eight recorded substep positions matched
elementwise across all 100,360 spectral entries, 602,160 derivative
entries, all likelihood terms and 270 force entries. Every array
in the HMC record matched. CPU replay of the recorded spectra and
Jacobians reproduced all four decisions. The maximum absolute acceptance
probability difference was below $3.1\times10^{-12}$. Both runs rejected
the first chain's proposal and accepted the second. This validates
readout consistency at these inputs. It does not establish posterior
convergence or precision against another Boltzmann solver.

| Memory in MiB | Full | Packed |
|---|---:|---:|
| Logical save arrays per slab | 392.91 | 95.37 |
| Cumulative JAX peak through first perturbation call | 1,408.62 | 634.86 |
| JAX peak over the whole process | 2,597.96 | 2,597.82 |
| Peak whole-device usage sampled each second | 6,951 | 5,415 |

The later projection brings both allocator peaks to about the same
level. Driver readings include reserved memory and other allocations
outside the live JAX arrays. Their 1,536 MiB difference is specific
to the two processes. One-second sampling may miss short peaks.

## Why test the saved state?

[DISCO-EB](https://arxiv.org/abs/2311.03291) predates the
[DISCO model comparison study](https://arxiv.org/abs/2612.34949).
Both solve perturbation equations directly. The performance comparison
needs to separate the integration algorithm, the mapping to GPU hardware,
and the inference workload.

| Aspect | DISCO model comparison, sections 2 and 4.1 | ABCMB research branch in this experiment |
|---|---|---|
| Perturbations | Rosenbrock Rodas5P, compiled per trajectory, similar wave modes grouped | Diffrax Kvaerno5 with fixed chord iterations, nested vmap over modes and cosmologies |
| Linear algebra | Traced sparsity and generated sparse operations | Schur elimination of multipole tails and cyclic reduction for additional tangent factors |
| Precision | Single-precision perturbation kernel and mixed host and projection arithmetic | FP64 including the physical RHS and all Schur operations |
| History | Keep the requested line-of-sight channels in the solver | Full state or the exact subset read by the existing perturbation table |
| Inference | 512 live points, 128 replacements per batch, slice nested sampling, compiled loop | Two chains, two Verlet steps, six spectral derivatives and full-target Metropolis correction |
| Planck data | Plik-lite TTTEEE and SimAll EE | Full Plik TTTEEE, Commander TT and original SimAll EE |

The published 1.7 ms per cosmology is for forward CMB spectra on a
4070 SUPER at batch size 128. The single-cosmology result in section 3.2
is 32 ms. Neither number times a gradient evaluation on a T4. The
paper's 860,000 to 890,000 cosmologies in under 20 minutes count
likelihood evaluations throughout nested sampling, including slice moves.
The ABCMB timing includes the cost of spectral derivatives and a smooth
force, with the lowE lookup included in the value.

The [DISCO-EB integration kernel](https://github.com/cosmo-sims/DISCO-EB/blob/adb5458e68d74031578db55fc96005b789fc0e00/src/discoeb/solver/_kernel.py#L519-L547)
accepts a save hook. The [DISCO-CMB source component](https://github.com/cosmo-sims/DISCO-CMB/blob/a21dde0a750245713c901689801c7399f116cef6/src/discocmb/sources/_component.py)
requests seven output channels. We adopted selective saving in ABCMB
and kept ABCMB's table, derivative interface and species equations.
We did not port the integrator or the source definitions.

## Readout invariant

Write $y(t,k)$ for the state and $P$ for a coordinate selection that
depends only on the species layout. The existing table $F$ has a packed
reader $R$ satisfying

$$
F(y,b)=R(Py,b), \qquad
\partial_\theta(Py)=P\,\partial_\theta y .
$$

Here $b$ includes the background, time grid and parameters, shared by
both evaluations. This identity only concerns the **readout**. The
high multipoles couple back to the low moments inside the ODE and
remain in every solve. The save hook projects after dense interpolation.
For this model the 25 saved coordinates are the metric, one CDM variable,
two baryon variables, three moments of each photon intensity and
polarization hierarchy, three massless-neutrino moments, three moments
of each of three massive-neutrino momentum bins and three fluid corrections.
The table still applies the radiation streaming substitution with the
original metric calculation. Unsupported species fail explicitly.

Two chains, 100 modes per slab, 500 requested times, a primal and four
active tangents at eight bytes per number give 392.91 MiB for 103
components and 95.37 MiB for 25. The bytes count the logical save
arrays. The full run includes the interpolated table, the line-of-sight
projection, lensing, runtime workspaces and the allocator.

## How much does waiting for slow modes explain?

[Step counts](steps.json) come from a separate CPU forward solve with
the same two seeds and 200 wave modes. The 400 trajectories took
335 to 886 attempted steps each, with a mean of 550.79. Of 220,316
attempts, 22,054 were rejected. For a fixed grouping of trajectories
into batches $g$, the fraction of active iteration slots is

$$
u=\frac{\sum_i n_i}{\sum_g |g|\max_{i\in g} n_i}.
$$

| Adjacent modes per group | Active slots | Sequential iterations over all groups |
|---:|---:|---:|
| 100 | 73.98% | 1,489 |
| 50 | 83.58% | 2,636 |
| 25 | 87.50% | 5,036 |
| 10 | 94.33% | 11,678 |

At the current group size, eliminating every inactive slot would give
a factor of 1.35 under an equal-cost, work-proportional model. Smaller
groups would require more sequential iterations. This is a work estimate,
not measured GPU occupancy or a speed prediction. It points to per-step
work and kernel scheduling as higher priorities for the next profile.

## Reproduction

Use the [Planck data and locked environment](../README.md) and a fresh
output path. The [GPU source](https://github.com/irosphis/ABCMB/commit/1e941188bc374811cdce1bdddab6fc8bdd4c85ae)
used the preceding cyclic reduction variant as control. The statistics
script and the numerical comparison were added after the job started.

From the repository root run

```sh
python -m pytest -q pytests/test_moment_history.py
cd research/planck
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false python hmc/moments/steps.py steps.json
mkdir moment-results
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 > moment-results/gpu_samples.csv &
monitor=$!
bash hmc/moments/benchmark.sh moment-results
kill "$monitor"
python hmc/moments/study.py moment-results --output measurements.json
for name in full compact
do
  JAX_PLATFORMS=cpu python hmc/replay.py --data data --out "moment-results/$name" --report "$name.json"
done
```

Use UTC for telemetry. The run used separate Python processes in the same
VM with one shared JAX compilation cache. The cold calls see different
cache contents. The four matched batches exclude all compilation events.
