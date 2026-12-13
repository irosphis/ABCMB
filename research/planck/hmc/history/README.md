# Removing full-history transposes from perturbation derivatives

[GPU trace summary](traffic.json) · [Trace driver](trace_slab.py) · [Solver change](../../../../abcmb/utils/indexed_save.py) · [HMC method](../METHOD.md)

2026-12-14 · [Paired results](paired.json) · [Timing log](summary.json) · [Exact comparisons and memory](numbers.json) · [Acceptance replay](replay.json)

**A two-chain gradient evaluation dropped from 148.87 to 86.77 seconds on the same T4.**
Changing how the solver saves derivatives cut warm wall time by 41.7%.
The ten matched positions gave identical spectra, spectral derivatives,
likelihood components and forces. This comparison uses full Planck
likelihoods and the implicit JVP on the research branch. It measures
one optimization within that branch. There is no posterior estimate.

![T4 gradient evaluation times and separate L4 kernel profile](timing.png)

## Matched Planck calculation on a T4

We used the [solver at 1ecc6e7](https://github.com/irosphis/ABCMB/commit/1ecc6e76338368c741d3cb64dba0ca145af517db)
on a Tesla T4 with 15,360 MiB and driver 580.82.07. The run used JAX
0.8.1 in FP64 and BlackJAX 1.3. The [theory runner](../boltzmann.py)
evolved 601 wavenumbers in six groups of 101, discarding five padding
entries. It computed lensed TT, EE, BB and TE through $\ell=2508$.
The target combined Planck 2018 full Plik TTTEEE, Commander TT and
the original SimAll EE without lensing reconstruction. The same
[physical model and priors](../METHOD.md) covered six cosmological
parameters and 21 nuisance parameters.

Both paths used `implicit_jvp=True` and the same multipole Schur solver.
Only `indexed_saves` changed. We ran the new path first, then evaluated
the original saves at exactly the same physical coordinates on the same
GPU in the same process. Two initial states and eight substep positions
gave ten paired points. Only the four two-chain substep batches entered
the warm timing means. No warm stage reported a backend compilation.
The runs were sequential and the sample is small, so the spread between
batches does not bound systematic variation in clock speed.

A gradient evaluation takes a pair of physical parameter vectors and
computes the lensed spectra, six spectral derivatives, the log target
and the force from the smooth terms. It includes the exact SimAll value.
The timings synchronize the device before and after each stage. They
exclude disk writes, momentum generation and the Metropolis test.

| Mean time in seconds | Background | Perturbations | Spectra and lensing | Likelihood and contraction | Total |
|---|---:|---:|---:|---:|---:|
| Standard | 5.15 | 135.72 | 7.99 | 0.0122 | **148.87** |
| Indexed | 5.16 | 73.63 | 7.96 | 0.0128 | **86.77** |

The perturbation speedup was **1.84×**. The complete evaluation
speedup was **1.72×**. Per-batch totals ranged from 148.00
to 150.15 s for standard saves and 86.21 to 87.95 s for indexed
saves. The modified perturbation stage still takes 84.9% of the total.
A follow-up kernel trace of that stage would help distinguish time spent
in the implicit solves from interpolation and other data movement.

We compared all 100,360 power spectrum entries and
602,160 spectral derivative entries, including TE
near its zeros. All matched elementwise. So did all 27 physical force
components per point, all three likelihood terms and the prior. The
maximum absolute change in the total Planck log likelihood was zero.
The [paired report](paired.json) includes residuals and reference norms
by spectrum, direction and point. Tests on a finite set of points cannot
establish equality throughout the parameter space.

### Startup and memory

The initial model preparation took 116.05 s (49.72 s in compiler events).
The first indexed perturbation call took 404.09 s (293.65 s in compiler events).
The first standard call took 416.68 s (246.29 s in compiler events).
The control reused the already compiled background, projection and
likelihood functions. These first calls therefore have different cache
conditions. Compiler events cover backend compilation only.

From the start of model preparation to the end of both HMC rounds,
19.37 minutes elapsed, including compilation, metric construction and
the intervening host work. Finishing the reference calls brought the
total to 36.47 minutes. These figures exclude installing packages, downloading
data and loading the likelihoods. During the combined run, one-second
`nvidia-smi` samples peaked at 7,505 MiB and the JAX allocator
reported a peak of 3,065.5 MiB in use. The samples can miss brief peaks.
Neither peak isolates the effect of the change on memory.

### Two real HMC rounds

The indexed path ran two fixed-length velocity Verlet steps per round
with step size 0.65. Both chains reuse the initial force. A round proposes
one new position per chain and costs two new batched gradient evaluations.
The synchronized round times were **176.61 and 174.05 seconds**. Three
of four proposals were accepted. The control reevaluated recorded points,
so the paired timing ratio measures force evaluations. We have no
independent control chain or estimate of effective samples per second.

The [CPU replay](replay.json) used the recorded GPU spectra and Jacobians,
CPU clipy, the same random keys and a separate NumPy implementation of the
trajectory. All four decisions agreed. The maximum absolute difference in
the log acceptance ratio was $3.03\times10^{-12}$ or less. In the second
chain of round one, the uniform draw was 0.82253. The acceptance probability
was 0.83527 with the raw lowE correction and would have been 0.81870
without it. This single decision changes if lowE is omitted. The replay
checks the transition using the same likelihood implementation. Independent
theory accuracy and posterior convergence remain open.

## Why one output time can move a whole history

The solver saves an interpolated state for each wavenumber and cosmology at
a sequence of requested times. The adaptive steps need not align with the
output grid. Let $H_{d,k,b,t,s}$ be the saved derivative of state component
$s$ in parameter direction $d$ for wavenumber $k$, cosmology $b$ and output
index $t$. For each active lane the next write is

$$
H_{d,k,b,i_{kb},s} \gets \dot y_{d,k,b,s}.
$$

The output index $i_{kb}$ is shared across derivative directions. On the
tested JAX stack, vectorizing the JVP with a shared index puts the direction
axis inside the scatter update window. The compiled program rearranges
the entire tangent history around the scatter. In the GPU executable for
the first group the two transpose results have shapes
`[101000, 4, 103]` and `[4, 101000, 103]`. Here 101000 combines 101 modes,
two cosmologies and 500 requested times. The four directions cover the
cosmological parameters that affect perturbations. The primordial amplitude
and tilt enter later.

The [baseline](https://github.com/irosphis/ABCMB/commit/36e977c793a85b2525dafe7686b840041c1538ad)
used `implicit_jvp=True` on an NVIDIA L4 with 23,034 MiB, driver 580.82.07,
JAX 0.8.1, Diffrax 0.7.1, Equinox 0.13.2, and FP64. Lowering and compilation
took 287.83 s. The three synchronized calls took 10.323, 10.162, and 10.161 s.
A fourth call under the profiler produced 244,361 GPU activity events over
10.583 s. Their durations sum to 10.091 s and their union covers 10.091 s.

| HLO result shape | GPU kernel | Calls | Sum of durations |
|---|---|---:|---:|
| 101000 × 4 × 103 | `loop_transpose_fusion_1` | 1,090 | 3.091 s |
| 4 × 101000 × 103 | `loop_transpose_fusion` | 1,090 | 3.201 s |

The two kernels account for **62.35% of summed GPU event time** in this
one group. We matched compiled HLO shapes and kernel names to the device
trace. The inner save loop can execute more than 500 times as different
lanes reach output times on different steps. We cannot attribute every
other fused kernel to a single stage of the numerical algorithm.

One table contains $4\times101\times2\times500\times103\times8=332896000$
bytes. Counting one read and one write per transpose gives 1.451 TB of
logical traffic over the traced call, or 231 GB/s during those kernels.
Physical DRAM traffic would require hardware counters. The profile excludes
the other five groups, projection, lensing, and likelihood evaluation.

## Implementation

With `indexed_saves=True`, the custom JVP gives each direction its own
identical integer index $i_{dkb}=i_{kb}$. Naming the direction axis in
`jvp_stage` lets the derivative rule express this identity with a mapped
index. JAX can scatter directly into the direction-major layout. Inactive
lanes use an out-of-bounds index and the scatter drops the update. The
integer index carries no derivative. Derivatives of interpolated values,
including the effects of moving times, are computed before the write.

The adapter preserves every output time and every state component. It
leaves the differential equations, primal iterations, implicit derivative
equations, step controller, and spectrum calculation unchanged. It is off
by default. It relies on the pinned Diffrax loop interface and Equinox
buffer method `_op`, so recheck these interfaces when upgrading. The
supported configuration here uses a single array with `SaveAt(ts=...)`,
the fixed-iteration Kvaerno5 solver, and forward mode. A plain unbatched
JVP uses its original index. The tests cover different adaptive step
counts, moving output times, masked writes, and multiple directions.

## Isolating the cost of a longer history

The [CPU reproducer](write_cost.py) evolves $dy/dt=-ky$ with adaptive Heun,
16 rates per chain, two chains, 103 states, four derivative directions and
FP64. Only the requested output count changes between rows. We compared
every returned value, tangent, and step count. All were equal between the
two implementations at each grid size. The step counts stayed fixed across
all four grids, ranging from 80 to 471 depending on the lane.

| Requested times | Standard saves | Indexed saves |
|---:|---:|---:|
| 125 | 0.615 s | 0.130 s |
| 250 | 2.165 s | 0.132 s |
| 500 | 8.982 s | 0.156 s |
| 1,000 | 38.573 s | 0.177 s |

[Individual times](write_cost.json) are synchronized, with one untimed
call per executable followed by two measured calls per variant in ABBA
order. The large factors in this example depend on the deliberately
inexpensive right-hand side.

With $T$ requested times and $W$ executions of the save loop, rearranging
the table on each execution moves data proportional to $WT$ at fixed
batch and state sizes. The cost can grow quadratically when $W$ grows
with $T$. A direct scatter only needs to write the selected rows. At
500 times, the [optimized CPU HLO](layout.json) contains a tangent
scatter with indexed axes 0, 1, 2 into `[16,2,500,4,103]` in the baseline.
With the new rule it indexes axes 0, 1, 2, 3 into `[4,16,2,500,103]`.
The full-sized copy and transpose instructions disappear from this CPU
example. [The inspection script](layout.py) lists static instructions.
The L4 trace above measures executions of the original GPU kernels.

### Reduced physical calculation

The same AMD EPYC 9V74 host with a four-CPU quota ran the two versions of
ABCMB with 38 modes and $\ell_{\max}=64$. We kept the implicit JVP enabled
throughout. The [CPU record](cpu.json) labels the standard version
`original` and the indexed version `implicit` for consistency with
[the existing runner](../paired_cpu.py). The first call of each variant
includes compilation. The remaining calls used ABBA order starting with
the standard version.

| Perturbation calculation | Standard saves | Indexed saves |
|---|---:|---:|
| First call | 137.36 s | 110.30 s |
| Warm mean | 60.19 s | 40.22 s |

That gives **1.50×** on the warm perturbation calculation. The lensed
TT, EE, BB, and TE values and their six cosmological derivatives were
elementwise equal at both test points. The CPU timings exclude projection
and likelihood evaluation. Different physical resolutions preclude a
direct CPU versus GPU throughput comparison here.

## Reproduction

Use the [pinned environment and data](../../README.md) and run from
`research/planck`. The GPU trace parser also needs `ijson==3.4.0.post0`.
The isolated CPU experiment and the CPU spectrum comparison do not read
Planck data. Use fresh output directories.

```bash
export PYTHONPATH="$PWD:$PWD/hmc:$PYTHONPATH"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/history/write_cost.py
python hmc/history/layout.py > layout.json
python hmc/paired_cpu.py cpu-results --paired-saves
python -m pytest -q ../../pytests/test_{indexed_save,implicit_jvp,hierarchy_schur,linear_stages,outer_jit}.py

unset XLA_FLAGS
export JAX_PLATFORMS=cuda,cpu
mkdir trace-run
(
    cd trace-run
    python ../hmc/history/trace_slab.py
    python ../schur/read_trace.py
    python ../hmc/history/traffic.py out > traffic.json
)
python hmc/run_forces.py --data data --paired-saves --rounds 2 --out paired/out
python hmc/paired.py paired/out
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false \
    python hmc/replay.py --data data --out paired/out
```

The focused solver regression suite passed all 29 tests.
[The figure script](plot.py) reads the two JSON reports next to it.
The trace driver accepts `--indexed-saves` for a separate capture in a
fresh directory. The traffic summarizer expects the two baseline
transposes. If either shape or kernel name no longer matches it raises
an error. Inspect the new HLO and trace before drawing conclusions.

After the paired test we also added a command that runs the indexed HMC
path by itself. It skips the control replay. For example, with the same
GPU environment and data, run the following in a fresh directory for output.

```bash
python hmc/run_forces.py --data data --indexed-saves --rounds 2 --out indexed/out
```

The T4 measurement above used `--paired-saves`. The standalone command
shares that proposal path. We checked its argument handling locally.
