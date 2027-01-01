# Five moving observables in the live sensitivity path

[Implementation](source_response.py) · [Physical replay](source_response_check.py) ·
[Joint optical trial](packed_trial.py) · [Width comparison](response_width.py)

## What can be shared

For a scalar mode, let $y_k$ contain the 25 observed perturbation moments
and let $b$ contain the 34 background and geometry coefficients evaluated
at a physical output time $x_j=\log a_j$. The coefficients depend on
cosmology, but all Fourier modes of that cosmology can use the same
$b$ and the same four derivatives $D_i b$. Only the first four sampled
cosmological parameters affect these histories. The last two parameters
enter through primordial power.

At fixed radiation-streaming branch, the pinned [source reader](source_moments.py)
is linear in $y_k$. It produces four primary CMB source fields and the
matter contrast for linear lensing. Its forward response is

$$
 C_{kj} = L_k(b_j)y_{kj}, \qquad
 D_i C_{kj} = L_k(b_j)D_i y_{kj}
   + \left(\partial_b L_k(b_j)\,D_i b_j\right)y_{kj}.
$$

The merged ODE solution contains the moving-time correction already,

$$
 D_i y_{kj} = \left.\partial_i y_k\right|_{x_j} + y'_k(x_j)D_i x_j.
$$

The coefficient derivative still includes $D_i x_j$. It also
includes the background, visibility, geometry and parameter dependence.
Moving UFA and EFA boundary corrections remain in the integrator.
The sampled RSA gate is held fixed on each smooth piece with the same
strict inequality as the native reader. No smoothness is assumed through
a change in the first hit. The final observer knot contributes only to
the matter history.

## Execution

The calculation uses JAX forward mode on the existing scalar formula.
It broadcasts the background coefficients across modes and selects
between branch outputs with one mask on the five fields. This avoids
batching a conditional over the 25 perturbations and 34 inputs at
every point. Each solve still returns its full 25-moment history.
Reduction happens in the optical program. A five-field intermediate
therefore gives no guarantee about peak memory or elapsed time.

For eight positions, 164 modes and 500 observations, a complete FP64
history of the primal plus four directions has 656,000,000 bytes.
The corresponding five-field table has 131,200,000 bytes. These sizes
exclude angular projection and temporaries. Both optical arms use the
[four dynamic transfer columns](../projection/PACKED-BANDS.md).
Both return all six physical derivatives and all 27 score derivatives.
The original SimAll table remains in the value and outside the smooth force.

## Two-row CPU replay

The [measured response](source-response-host.json) used the archived 200-mode,
500-time, two-row FP64 histories on a shared AMD EPYC 9V74. Across the
five fields and five columns the largest relative Euclidean discrepancy
was $8.23\times10^{-12}$, rounded up. The largest absolute discrepancy
was $5.83\times10^{-10}$. The observation times and their derivatives
were refreshed for both methods. Their maximum difference from the
archived clocks was $6.76\times10^{-11}$, rounded up. The radiation
streaming cut arrays agreed exactly.

| Reader | XLA temporary bytes | Warm times in seconds |
|---|---:|---:|
| Native ABCMB output and source tables | 562,629,904 | 4.577, 5.189, 3.662 |
| Broadcast coefficients and select five outputs | 225,688,000 | 0.946, 1.348, 0.458 |

These timings cover observation alone, with a shared CPU and substantial
run-to-run variation. The temporary bytes are compiler estimates. A
development version that vectorized a conditional on all the inputs
needed 932,272,000 temporary bytes. Moving the gate to the outputs
reduced this allocation. The GPU comparison below measures a different
scope including the rest of the projection and the likelihood.

## Reproduction

Use the CPU inputs from the [two-row stage comparison](STAGE-FIELDS.md).
The replay holds the saved moments fixed while comparing the two
observation operators with a common refreshed thermal background. It
records any change in the observation clock relative to the archive.

~~~bash
export JAX_ENABLE_X64=true
JAX_PLATFORMS=cpu MODAX_TARGET=cpu python -m modax_pe.source_response_check \
    dual.npz fields-result.npz cpu-observer.json
~~~

For the GPU run use the pinned [matched position bank](BAND-FORCE.md)
and the selected-save overlay from the four-column trial in an empty
directory.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" packed-force "$POSITIONS" \
    --sources --measure-width
~~~

The calls alternate ABBA and BAAB on the same evolved inputs. The
reported optical comparison excludes the first two groups. Numerical
checks include all six groups, absolute $D_\ell$ errors across TE zeros,
six Jacobian residuals and finite differences of the smooth components.

## Launch width

The optional final stage compares two synchronized eight-row launches
with a sixteen-row launch. The device receives the same encoded arrays
in both layouts. The trial checks status, accepted and rejected work,
and the byte digest of every returned FP64 history in the first call
of each layout for each group. Host preparation, transfers for checks
and array assembly are outside the timings. The first calls are recorded
separately. The trial reports a skip if the allocation estimate exceeds
95 percent of the available allocator limit.

Each warp advances until its longest active trajectory finishes. For
lane attempt counts $n_{i,p}$, the padded work estimate is
$32\sum_w\max_{i\in w} n_{i,p}$ in interval $p$. The estimate accounts
for the separate anchor, follower and passive optical-depth cohorts.
This metric treats every attempted step equally. Actual steps can
differ in cost. Report the synchronized elapsed time alongside it.

## T4 results with the original clipped times

[Run record](live-sources-t4.json) · [GPU code](https://github.com/irosphis/ABCMB/tree/7fbd7b18befa0e3bb48827181af5fcf13704f425/research/planck/hmc) · [Live sampler options](RUN.md#optional-optical-response)

Both paths use [four transfer columns](../projection/PACKED-BANDS.md),
the weighted response controller with the passive optical-depth check,
a Kvaerno3 thermal history, and identical modax/Enzyme histories. The 25
moments are still saved by the ODE solver. Only the subsequent formation
of the optical sources changes. All 48 physical rows were used for
numerical checks. Warm means use the last four groups of eight, with two
calls per operator per group in balanced order.

| Optical operator | First synchronized call (s) | Warm mean (ms) | JAX temporary MB |
|---|---:|---:|---:|
| Packed transfer columns | 90.94 | 206.55 | 520.46 |
| Packed with five moving sources | 85.47 | 193.35 | 466.99 |

The four paired speed factors were 1.075, 1.078, 1.051 and 1.069. This
saves 6.39% of projection and scoring time. The separately timed shared
evolution cost 975.28 ms, giving a combined speed factor of 1.011.
Host preparation, transfers and the sampler are outside those times.
The first call includes compilation. Temporary allocations are compiler
estimates.

All four lensed spectra, Plik, Commander, SimAll and the prior had zero
maximum absolute difference on these rows. The largest
relative difference for a spectral Jacobian column over one group was
$2.11\times10^{-11}$. For the scaled six-coordinate smooth force it
was $7.84\times10^{-13}$ and the nuisance forces agreed. Each separate
CPU Cobaya adapter check agreed within $3.87\times 10^{-12}$ per
component. The first-row finite differences of the smooth force differed
by 0.284%, 0.376% and 0.822% at radii 0.4, 0.12 and 0.04 in the stored
coordinate scales. The associated plus/minus pairs changed five, three
and one SimAll scores. These changes are one reason to retain the
explicit acceptance calculation with the original lookup.

### Two groups of eight versus one group of sixteen

The width experiment ran after the optical comparison. It passed the
allocator estimate. All three sets of 16 cosmologies returned identical
history SHA-256 digests and counters between layouts. The wide
executable took 42.54 s to compile. Its 1.96150 s mean time for 16
models was essentially the same as 1.95593 s for two calls with eight.
The estimated padded warp work fell by 1.24%. That change provided
no measurable throughput benefit in these calls. The session that
held both widths reached a sampled peak of 14,441 MiB. This includes
the allocator pool, both optical executables and verification buffers.
Keep eight rows per live sensitivity group on the T4.

The comparison is about parallelism inside a single derivative call.
The number of independent chains can exceed the group size. The
32-chain driver processes four such groups.

### Raw records

Extract the private archive in a fresh directory, run
`sha256sum -c MANIFEST.sha256`, then follow the README to reproduce
the reduction. All 30 files passed verification and the recovered
summary matched byte for byte.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| [Part 1](https://drive.google.com/file/d/1aS-EsothnqaNMpclbKXVZV379zN5yzWm/view) | 52121361 | `cc6f0447199d81aa27c75e0b54cfe988e45dc077d5c27d88ab3919e86b7faa7a` |
