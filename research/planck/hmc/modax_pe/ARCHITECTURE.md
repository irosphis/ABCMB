# Why do ABCMB and DISCO have different costs?

[Measured T4 breakdown](BOUNDED.md) · [Current DISCO protocol](DISCO.md) · [Moving-grid changes](../projection/CHANNELS.md) ·
[Shared projection and pipelining](SKY.md) · [Original T4 trial counts](../forward/COUNTS.md)

## 1. Physical problem

A linear Einstein–Boltzmann system can be written, for one mode, as

$$
  y'_k(t)=A_k(t,b(t),p)y_k(t),\qquad b'=g(b,p).
$$

Here $b$ denotes a single background and thermal history for a
cosmology, and $p$ denotes the sampled parameters. Distinct modes
of the same point are independent once $b$ is available. Sharing it
is physically justified. Reusing it across different baryon densities
or different cosmologies without accounting for their evolution
would change the calculation.

The ABCMB implementation here inverts the optical depth, computes
HyRex recombination on the CPU, and passes a tabulated history to
the modax reader. DISCO-EB accepts the midpoint supplied by this
calculation. Its own background, visibility and perturbation
components generate a smaller set of outputs tuned to DISCO-CMB.
[Settings and conventions](../reference/README.md) include the photon
temperature, primordial pivot, neutrino mass and helium fraction.
The comparator explicitly converts physical densities to the
density parameter convention in the pinned DISCO constructor.

Two properties limit what a speed comparison can prove.

* The effective radiation and neutrino treatments, late-time closures,
  ionization prescriptions and transfer grids differ. DISCO's lensing
  potential combines an exact low-multipole projection and a Limber
  calculation. This ABCMB configuration uses Limber throughout.
* A likelihood is much more sensitive to some spectral directions
  than others. With ten common physical inputs the earlier centered
  Planck residual relative to tight CLASS was 0.267 for ABCMB and
  0.662 for DISCO [at those settings](../forward/CHORD.md). Both
  numbers include model and numerical effects. They cannot be read
  as posterior biases. Check common positions and individual
  components before attributing a numerical difference to the solver.
  The [physical gradient decomposition](FORCE-ORIGIN.md) separates
  different source derivatives from a changed likelihood response.

## 2. Numerical algorithms

An implicit step exploits the common matrix $I-\gamma h A_k$ across
its stages. The forward derivative in direction $j$ follows

$$
 u'_{kj}=A_k u_{kj}+(\partial_j A_k)y_k,\qquad
 u_{kj}=\partial_j y_k .
$$

The second term includes the background response. In an adaptive
solver, moving start, switch and output times matter. For a continuous
state crossing a moving event, the fixed-time sensitivity acquires
$(f^- - f^+)\,\partial_j t_*$.
[Switch tests](SWITCHES.md) treat UFA and EFA in this way while
keeping ABCMB's sampled first-hit RSA clock explicit. Raw lowE is
another discrete operation, handled in the final acceptance test.

There are six physical parameters but only four affect the linear
evolution in this model. The amplitude and tilt enter in the spectrum
integral. A single batched seed can represent the same parameter
direction at different cosmologies because the Jacobian is block
diagonal over independent rows. It cannot collapse the four physical
columns into one. A separate tradeoff is how many directions to keep
in one thread. On the T4 the original four-column implementation used
16.36 s per pair. Using one column per thread and dropping frozen
states in the late phases brought it to 2.40 s
[for perturbations alone](WIDTHS.md). This recomputes primal
trajectories to reduce the per-thread working set.

Older measurements at common wave numbers show why one cannot assign
the entire gap to tight coupling. The early-phase CUDA path attempted
175,550 steps per pair, compared with 59,300 for DISCO-EB in single
precision. With the same DISCO equations but different error weights the
number of attempts dropped while elapsed time rose. The longest lane,
memory per lane and trajectory count all affect runtime. Those counters
belong to the [specified earlier binaries](../forward/COUNTS.md).
Current modax timings require their own counters.
[Early and late systems](EARLY.md) omit stationary equations.
[Optical depth](OPTICAL-DEPTH.md) accounts for exact zero directions.
[The time-coordinate study](RADIATION.md) separates the effect of a
logarithmic ceiling from the error-controlled part of the work.

## 3. Code and data layout

The bottleneck moves when an earlier stage becomes cheap. In a
[32-position FP64 batch](BATCHES.md) the optimized ODE stage took
1.774 s, while reconstruction, projection and score took 14.238 s.
Even a zero-cost ODE would reduce that 19.885 s total by about 9%.
Profiling a joint call gives a different balance. The eight-row
evolution took 5.586 s and the final stage 8.049 s out of 16.309 s.
All are warm medians. They motivate the following changes.

| Work in the measured path | Change implemented here | What stays fixed |
|---|---|---|
| Every phase asks for 500 saves per mode, including clipped duplicates | [Pack consecutive phase windows](windows.py) and restore indices, falling back on overflow | All physical times, boundaries, solver and tolerances |
| Ten dense products at each time | [Four sparse products](../projection/channels.py) using the exact nonzero KSet panels | Original wave queries and source convention |
| Repeated cubic slope solves | [Precompute linear maps](../projection/lens_map.py) | Moving lensing query and original linear matter model |
| Every cosmology evaluates its own oscillating kernels | [Apply one radial table](../projection/shared_sky.py) to the rows and directions together | Physical source histories, with a changed discrete quadrature |
| A rescaled grid perturbs large-angle derivatives | [Native long wavelengths](../projection/long_waves.py) with complementary physical weights | Exact low-wave contribution where the rescaled weight vanishes |

ABCMB retains 25 output fields at 500 times. The seven DISCO fields at
600 times are closer to the final projection. With 200 modes, eight
rows and five value/derivative columns, the final ABCMB history
occupies 800,000,000 bytes in FP64. The analogous seven-field FP32
buffer for the same 200 modes occupies 134,400,000 bytes. This ratio
describes a data volume. It does not predict a runtime ratio. The
window change removes redundant requests before that final history
exists. The [five-field path](SOURCES.md) emits four coarse
temperature and polarization channels and the matter density from
inside each wave tile after applying the moving-time derivatives.
The resulting full FP64 output is 160,000,000 bytes. The 25 fields
are still needed locally within a tile.

## 4. GPU and host execution

A task consists of many time-ordered trajectories with different step
counts. They run independently over cosmologies and wave numbers.
The projection is a different workload. A rectangular contraction
can reuse each table entry across all rows, all derivative columns and
potentially many steps. This is much closer to a throughput-oriented
matrix multiplication.

[The split execution path](pipeline.py) allows the CPU to prepare batch
$i+1$ while the GPU consumes batch $i$. Let $H$ be CPU preparation
time, $G$ device time including transfers and $n$ the number of
independent batches. Ideal serial cost is $n(H+G)$. Ideal cost with
one batch of look-ahead is $H+G+(n-1)\max(H,G)$. It includes start
and drain. Transfer and scheduling overhead can erase this gain.
A single chain cannot prepare a future accepted cosmology before its
current transition completes. Independent batches or disjoint chain
groups can use this overlap.

The [pipeline driver](run_pipeline.py) recomputes the background,
integrates the equations, evaluates the complete Planck score and
returns a smooth derivative when requested. It requires the serial
and overlapping results to match element by element, including
adaptive counters. A reversible proposal can use an approximate
force, but the supplied score in the acceptance ratio must still be
the intended endpoint target. A faster local projection alone does
not establish an HMC throughput gain.
