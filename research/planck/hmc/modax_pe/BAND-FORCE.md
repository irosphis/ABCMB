# Live physical derivatives on the banded grid

[Packed transfer experiment](../projection/PACKED-BANDS.md) · [Device calculation](band_force.py) · [Optical derivatives](../projection/compact_response.py) · [Audit](band_force_report.py) · [Force decomposition](band_force_parts.py) · [Measurements](band-force-t4.json) · [Contractions](band-force-parts.json)

## Measured operation

Each invocation reads eight different 27-dimensional parameter vectors.
ABCMB evolves a fresh background and HyRex recombination history. Four
dynamical directions use the compact modax 0.9.0 and Enzyme integration.
The primordial amplitude and tilt enter during projection. For each row,
the program produces lensed TT, EE, BB and TE spectra, three Planck 2018
likelihood terms, the prior, and a 27-component gradient. Plik TTTEEE,
Commander TT and the prior supply its smooth terms. The value includes
the original SimAll EE lookup. Lensing reconstruction is off.

The [weighted 164-mode grid](EVOLUTION-BUDGET.md) and [optical
compression](../projection/COMPACT.md) change the numerical model.
Radial tables and band membership are fixed at the reference
cosmology. Distances, time displacements, the matter rays, primordial
power and lensing are differentiated. The four evolutionary responses
carry moving-boundary and moving-output terms. The new path uses the
anchored response controller and delayed optical-depth calculation.
The [frozen-proposal chains](BANDED-CHAINS.md) use a different operator
and do not recompute these columns per proposal.

## Synchronized times

All three jobs used a Tesla T4 with JAX 0.8.1, the same 48 positions
in the same order, and identical scales. Means cover calls 3 to 6.
The two new derivatives share one physical evolution per group.
Their order alternates. The columns implementation forms all six
spectral derivatives and contracts them with the likelihood derivative.
The transpose applies the optical cotangent without retaining the full
six-column output. Both differentiate the same approximation.

| Operator | Perturbations (s) | Projection and score (s) | Sum (s) |
|---|---:|---:|---:|
| Earlier ABCMB mixed precision | 1.57345 | 0.70936 | 2.28281 |
| Banded ABCMB, six columns | 1.05068 | 0.23104 | 1.28172 |
| Banded ABCMB, transpose | 1.05068 | 0.25222 | 1.30290 |
| Conditional DISCO-CMB | 0.86188 | 0.16540 | 1.02728 |

The six-column device stages are 1.78 times as fast as the earlier
ABCMB stages. They still take 1.248 times the [conditional DISCO
time](DISCO.md). DISCO receives the ABCMB reionization midpoint and
its derivatives and has distinct physical and numerical conventions.
The stage comparison excludes CPU production, transfers, queue waits
and Markov updates. It cannot be read as a speed ratio for posterior
samples. The new CPU producer averaged 0.9852 s per group with overlap.
Device preparation averaged another 0.0720 s. The two contraction
methods were both timed on the same rows, so the job total does not
measure a single production pipeline.

The first attempt compiled the three CUDA images in 306.33 s and
then stopped because the packed CPU producer was unpacked incorrectly.
The fixed job, at `aa30fb003aeab35ce8d013723749e0099ffab755`, loaded
three images with identical binary hashes in 3.10 s. Host setup
took 116.61 s and optical setup 52.48 s. First calls including XLA
compilation took 44.45 s for evolution, 92.11 s for columns and
98.88 s for the transpose. The measurement program ran for 481.66 s,
including the 30.12 s finite-difference audit. The sampled board peak
over the complete job was 9,215 MiB. The JAX high-water mark observed
through the six response calls was 3.67 GB. These cover different
intervals and different allocations.

## Interpreting the gradients

The per-position statistic is $\|S(g-g_0)\|_2/\|Sg_0\|_2$
for the six cosmological components, with the fixed parameter scales
$S$ in the JSON. It can be large near a stationary point.
A second statistic measures the norm of the change in the linearized
log posterior over empirical posterior displacements. It includes
all 27 components. The reference for the first three rows is the
earlier full-double ABCMB calculation, itself a numerical approximation.

| Comparison | Median relative difference | 95th percentile | Median displacement norm | Centered score RMS |
|---|---:|---:|---:|---:|
| Earlier mixed ABCMB | 0.0480 | 0.2048 | 0.0425 | 0.04200 |
| Banded ABCMB columns | 0.1030 | 0.4540 | 0.1541 | 0.15011 |
| Conditional DISCO-CMB | 1.1615 | 4.7673 | 1.1277 | 1.00405 |
| Banded transpose versus its columns | 0.00000135 | 0.00000778 | <0.00001 | 0.000027 |

A difference between two models does not directly measure the
accuracy of automatic differentiation. At the first position a
centered difference recomputes the full physical spectrum for each
perturbed cosmology. All 21 nuisance coordinates use the same physical
sky. Dropping only the SimAll value from both sides gives the following
relative vector errors.

| Step in units of S | Cosmology | Nuisance | Pairs with changed SimAll |
|---:|---:|---:|---:|
| 0.40 | 0.002835 | 6.19e-6 | 5 |
| 0.12 | 0.003766 | 5.55e-7 | 3 |
| 0.04 | 0.008218 | 6.17e-8 | 1 |

The smaller cosmological step does not improve agreement. Numeric
noise or adaptive changes can dominate the difference quotient. One
position cannot validate all gradients or all switch surfaces. Each
unchanged repeat had the same score. A separate Cobaya process
rescored all 48 column outputs with a maximum absolute discrepancy
of $3.87\times10^{-12}$. Both interfaces use clipy.

## Where the change in force comes from

For one smooth score write $g=q+J^T d$ with partial derivatives
$q=\partial_x L$, $d=\partial_C L$ and $J=\partial_x C$.
The exact symmetric product identity is

$$
\Delta g =
\underbrace{\Delta q+\tfrac12 (J_1+J_0)^T\Delta d}_{\text{change from the sky}}
+\underbrace{\tfrac12 (\Delta J)^T(d_1+d_0)}_{\text{change from spectral derivatives}}.
$$

The stored columns permit this decomposition for the first eight
rows. Contracting each Jacobian on CPU reproduced its original scaled
GPU force to within $5\times10^{-13}$. For banded ABCMB versus full
double, the scaled RMS norms of the two terms were 0.48027 and
0.00721. Their vector sum had RMS norm 0.47997. The first term is
about 67 times larger. For banded versus earlier mixed precision the
corresponding two norms were 0.26286 and 0.00741. Thus a different
predicted sky acting through the Planck likelihood dominates this
sample. This decomposition cannot identify a single projection or
evolution setting as the cause.

## Reproduction

Use the [integrated response fixture](INTEGRATED.md) with 384 input
rows and a fresh output directory under the [locked setup](RUN.md).
Record board telemetry as in that setup.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" band-force "$POSITIONS"
python -m reference.verify_saved "$DATA" cobaya.json out/band-force/dual_*.npz
~~~

Run the second command in the separate CPU environment. The owner's
[matched archive](https://drive.google.com/file/d/1dB-n3vyAboyVsBosXBoNop35y0FuZTc2/view)
contains the required historical groups and the current numeric
outputs. To audit the saved measurements extract it and run the
following commands in the HMC environment with its module paths set.

~~~bash
sha256sum -c MANIFEST.sha256
python -m modax_pe.band_force_report out old fp64/forcesdouble reproduced.json
python -m modax_pe.band_force_parts "$DATA/baseline" out old fp64/forcesdouble parts.json
~~~

The first report was rebuilt byte for byte from the extracted archive.


## Direct HMC entry point

Use the same 384-row positions, data and upstream checkout in a fresh
work directory. No frozen response file enters this mode.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" band-hmc "$POSITIONS" \
  --block 8 --blocks 64 --steps 3 --dt 0.40 --seed 821379
python -m modax_pe.stream_analysis out analysis
~~~

The [joint operator](live_band.py) sends eight physical backgrounds
through a single host callback at each drift. Perturbations, all six
columns, the Planck contraction and the BlackJAX Verlet integrator
execute in a JAX scan on the GPU. The three drifts use three fresh
joint calls. The initial cached gradient is reused. A conditional
foreground move recomputes its own contraction on the retained sky
and columns. The one-bin SimAll secant affects only the proposal.
The Hamiltonian test uses the unmodified table, all priors and the
Jacobian of the parameter transformation. This run targets the
mixed-precision numerical endpoint used by the joint operator.
A failed solve or out-of-band distance invalidates the block.
The previous [direct T4 run](STREAM.md) is the full-double control
with the same step count, step size and seed.


## Overlap within a live Verlet drift

The [driver](RUN.md#fresh-physical-gradients) also accepts 16 or 32
chains. At a given drift all the new positions are known before the
first spectrum is evaluated. Partition them into groups of eight.
While the current group evolves on the GPU, the two CPU workers
prepare the next group's fresh expansion, recombination and derivative
buffers. An ordered JAX callback checks the next group's complete
six-parameter input against the exact bytes of the pending request.
At most one request can be pending. The queue drains before every
new drift. The foreground update reuses the final six physical
columns after the Metropolis decision. The metric, momentum draws
and acceptance decisions still apply to the entire population.

For equal-sized groups, let $H$ be CPU time, $G$ be device time
and $m$ the number of groups per drift. Ignoring other costs,
serial execution takes $m(H+G)$. With overlap the expected time is
$H+G+(m-1)\max(H,G)$. The first history and last device evaluation
remain exposed. Increasing the number of independent chains changes
the curvature estimate and the random streams. Compare the two
schedules at the same inputs to isolate the effect of overlap.

Four pilot batches use alternating execution order. Both schedules
must give bitwise identical values, forces, scores, coordinates, spectra
and derivative columns on every batch. The driver selects overlap only
on a positive median saving. No pilot proposal enters the chain.
[The host counters](chain_groups.py) check the actual number of
computations, queued results and completed previews within every
recorded block. For $m$ groups, three drifts and eight rounds there
must be $24m$ host calculations and $24(m-1)$ queued results when
overlap is enabled. All diagnostics exclude the pilot and reverse
block from these counts.



## Exact zero optical-depth columns on the live grid

The ordinary command keeps four physical copies. The optional
[passive direction](PASSIVE.md) skips a whole optical-depth copy
when the incoming sensitivity and all relevant forcing terms vanish
exactly over that interval. The other three copies keep evolving.
The event translations and moving-output corrections operate after
the interval solve as before. This optimization uses the existing
CUDA program and preserves the primary step controller.

For a 32-chain run with an explicit before-and-after comparison use

~~~bash
bash research/planck/hmc/modax_pe/planck2018.sh live164 "$INPUTS" "$WORK" \
  --chains 32 --blocks 32 --passive-tau measure --install
~~~

The comparison runs outside the chain on the four initial groups of
eight, alternates the two orders, and synchronizes the ODE calls.
It checks every returned value and tangent, the status and the
step counters. It records the number of FP64 elements with a changed
bit pattern in each column, including signed zeros. Numerical differences
abort sampling. The production trajectory uses the shortcut after
this audit. The unmeasured option is `--passive-tau apply`.
The schedule comparison of serial and overlapped host calls continues
to use the same optical-depth rule in both arms. A comparison between
population sizes therefore needs to disclose both options.
