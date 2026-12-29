# What changed the cost of ABCMB on the T4

[Measurements](matrix-t4.json) · [Numeric archive](https://drive.google.com/file/d/1LYB6x8IagBceBadd0m1xE984f4KaZwkD/view) · [Earlier implementation](BOUNDED.md) · [Conditional comparison](DISCO.md)

Keep the native, coloured modax Jacobian and unrolled Rodas5P stages
for physical trajectories. At the same eight positions, spelling out
the affine matrix did little for throughput. Putting the stages inside a
loop was more expensive even when sharing their coefficients. Reducing
optical work produced a much larger benefit.

## Cost of a physical batch

The ABCMB revision is `648045035885309a6c10761bcacbe9fcabc62f4a`.
All six batches have eight distinct cosmologies, 200 modes per cosmology
and 500 source times. The clock includes background evaluation, lensed
spectra, full Plik TTTEEE, Commander TT, the raw SimAll EE lookup and
priors. Lensing reconstruction is off. The joint evaluation adds the
physical derivatives of the six cosmological parameters and the smooth
posterior force. A secant of lowE is computed separately for diagnostics.
Neither time includes an HMC trajectory or an acceptance decision.

| Mean seconds per eight positions | Value | Joint | Joint evolution | Joint optics |
| --- | ---: | ---: | ---: | ---: |
| Conditional DISCO | 0.118 | 1.091 | 0.907 | 0.130 |
| Earlier bounded ABCMB | 0.648 | 3.934 | 2.351 | 1.465 |
| ABCMB with blocked Limber and angular response | 0.550 | 3.217 | 2.118 | 0.796 |

These are the final four synchronized batches after two exclusions.
Each row uses the same inputs on the same GPU model, across separate
allocations. The DISCO pipeline receives the reionization midpoint
and its derivative externally. [Model, discretization and output
differences](ARCHITECTURE.md) preclude a like-for-like inference claim.
The latest main pass used the explicit affine matrix, selected saves,
a reduced early system and mixed optics. The elapsed changes include
all those changes and run variation. No single change can be credited
for the full 18.2% joint improvement. Of the remaining 2.126 s gap,
1.211 s occurs in evolution and 0.666 s in optics. ABCMB also spent
0.261 s preparing the inputs including visible host waits. DISCO
accounts for its own background inside evolution.

Over all six batches the joint pass took 28.66 s serial and 21.85 s
with overlap, including fill and drain. Corresponding values for the
forward pass were 5.05 s and 3.96 s. The first forward and joint calls
including compilation took 199.56 s and 409.70 s after preceding setup.
The main GPU allocation peaked at 9,187 MiB in sampled board telemetry.
Overlapped and serial outputs agreed bit for bit.

## Inside the perturbation solve

Each row below has a separate setup call followed by six timed batches
in paired orders. Each implementation preceded each other implementation
three times. The primary reference was already compiled when these
probes began. Setup times in the JSON therefore have different amounts
of cache reuse. The clock here covers only integration and its device
synchronization.

| Implementation | Median seconds | Comparison |
| --- | ---: | --- |
| Native coloured, unrolled | 2.121 | Reference |
| [Explicit affine](AFFINE.md), unrolled | 2.128 | Within 1% of native on each pair |
| Affine, stage loop | 3.068 | 45% slower than native |
| Loop and [shared early coefficients](COUPLING.md) | 3.137 | Additional shared intermediate storage |
| Also reuse [equal stage times](STAGE-FIELDS.md) | 3.068 | About 2% faster than shared alone |
| Shared coefficients, full interpolation | 3.411 | Same outputs as [selected interpolation](SAVES.md) |
| Reused stage times, [anchored prefix](ANCHOR.md) | 2.851 | 1.081 times the throughput of reused times |

In the anchor pair the first trajectory still evolves under the original
ceiling. The other three retain adaptive control while relaxing the ceiling
before the first output. Actual attempts fell from 20,558,968 to
17,545,324. The primary spectra, likelihoods and primary counters matched
exactly. The largest relative change of the six scaled smooth force
components as a vector was 0.0463%. This is an approximate force.
The new four-way control places this change and [directed sparse
elimination](DIRECTED.md) on the fast unrolled implementation.

## Force and target checks

Against the full FP64 modax reference the maximum absolute difference
in the joint log likelihood was 0.06611 over 48 positions. The centered
RMS was 0.02504. None of these positions changed raw lowE score. The
smooth six-component relative force error had median 2.45%, 95th
percentile 11.68% and maximum 15.84% after diagonal scaling. A separate
Cobaya process checked 432 saved component rows. Its largest discrepancy
was below $5.46\times10^{-12}$. The common clipy implementation limits
this check to interfaces and conventions.

The [kick diagnostic](kick_error.py) also measures an absolute momentum
change in the coordinates used by the sampler. For physical coordinates
$x=x(z)$ the full transformed force is
$g=J_x^\top \nabla_x\log\pi + \nabla_z\log|\det J_x|$. A common
Gaussian split term and the transformation Jacobian cancel from the
difference at the same position. The kick discrepancy is
$\|\Delta p\|_2=\epsilon\|g_{\rm mixed}-g_{\rm double}\|_2$.

The archived diagnostic uses $\epsilon=0.58$, all 27 coordinates,
the lowE secant in both forces and the symmetric covariance root of
368 pilot rows, before the curvature cap. The first 16 rows were
excluded from the covariance. The median relative force difference
was 0.504% and the 95th percentile of the absolute momentum discrepancy
was 0.0292. The denominator and parameter set differ from the six-vector
measure above. Neither statistic bounds the trajectory error. The split
sampler uses a separate FP64 endpoint for the Metropolis decision.

## Reproduction

Use the [matched fixture](DISCO.md), modax-solvers 0.9.0,
numba-enzyme-cuda 0.5.0 and JAX 0.8.1. Run the GPU suite in a fresh
directory. Use the current analysis scripts from the fork.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline "$WORK/positions.npz" 4 0 6 single off off off off off bessel bounded panels response window off selected
python -m modax_pe.compare_pipeline out "$BASE/out" comparison.json --modes single --completed-probes
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.kick_error "$DATA" "$WORK/positions.npz" "$BASE/out/forcesdouble" out/pipelinesingle momentum.json --dt 0.58 --chains 16
```

For the production thermal schedule, reduced waves and unrolled
ordering controls, use a separate empty directory. These options
were not used for the timings above.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline "$WORK/positions.npz" 4 0 6 single off off off off off bessel bounded panels response off float32 selected reduce chain
```
