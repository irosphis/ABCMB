# Where ABCMB spends time compared with DISCO

[Two integration families at three accuracies](GRID.md) · [Matched posterior replays](../reference/REPLAY.md) · [Single-factor forward result](CHORD.md) · [New combined test against CLASS](COMBINED.md) · [Matched timings and scores](measurements.json) · [Plik contributions](response.json) · [T4 device trace](profile.json) · [Reproduce](#reproduction)

**On one Tesla T4, ABCMB took 14.57 s per pair of cosmologies and
DISCO took 0.0797 s.** The ratio was 183 at batch size two. Both
calculations returned forward lensed spectra without derivatives,
likelihood calls or sampling. The large runtime gap is already present
in forward theory. It cannot be explained by HMC or by which Planck
likelihood we use. The two implementations have different numerical
approximations, and their Planck likelihoods are measurably different.

![Same-device forward time and differences in full Planck scores](forward.png)

The DISCO package runs in a standalone reference process. ABCMB keeps
its own ODEs, line-of-sight integration, lensed spectra and inference
pipeline. Its core has no dependency on DISCO. See [the separate
inference workload comparison](../moments/README.md#why-test-the-saved-state).

## Forward stage measurements

We ran both programs sequentially on the same 15,360 MiB Tesla T4,
driver 580.82.07. The first pair warmed each program. Four further
pairs used the same frozen inputs with explicit device synchronization.
All times below are seconds per pair. The two component rows come
from separate synchronized measurements. DISCO's fused row comes from
a separate end-to-end call. Its split and fused spectra matched exactly.

| Forward work | ABCMB | DISCO | Ratio |
|---|---:|---:|---:|
| Background and perturbations | 11.526 | 0.06545 | 176 |
| Projection and lensing | 3.045 | 0.00916 | 333 |
| Total with synchronized stage boundaries | 14.571 | 0.07461 | 195 |
| ABCMB staged versus DISCO fused | 14.571 | 0.07967 | 183 |

The first stage accounts for 79.1% of the absolute staged difference,
the second for 20.9%. Solving either bottleneck in isolation leaves the
other one well above the entire DISCO budget. ABCMB spent 3.528 s
on the background and 7.998 s on perturbations. The four ABCMB totals
ranged from 14.16 to 15.12 s. The DISCO fused calls ranged from 59.4
to 116.8 ms. The final two were near 60 ms. We retained the slower first
two calls. The sample is too small to claim a stable ratio or a gain
from fusing the DISCO stages. CUDA reported a timing calibration warning
during reference warmup. These are synchronized host wall times.

ABCMB model setup was 114.06 s and its first pair took 283.98 s.
DISCO grid construction took 367.80 s, including its fiducial solve,
and the first fused call took 8.59 s. Program startup and installation
are outside these numbers. No comparison with the paper's batch size
128 has been inferred from this two-point benchmark.

## Numerical agreement on Planck

Both programs use flat LCDM, the same baryon and cold dark matter
densities, h, primordial amplitude and tilt, pivot 0.05 per Mpc,
2.7255 K, helium fraction 0.2454006, one 0.06 eV neutrino and
the baseline effective species count. Each DISCO input uses the
reionization redshift computed by ABCMB for that input optical depth.
DISCO therefore skips this inversion. Identical midpoint redshifts do
not guarantee identical ionization histories. The two codes also differ
in recombination, neutrino conventions, grids, integration tolerances,
lensing and precision. ABCMB uses FP64 in this control. The reference
uses DISCO-EB 2.7.0, DISCO-CMB 1.1.0 and modax 0.9.0 with the single
precision ODE kernel and default grid dtype. It uses the extrapolation
threshold from the [paper notebook](https://github.com/cosmo-sims/DISCO-CMB/blob/a21dde0a750245713c901689801c7399f116cef6/examples/planck_2018_extensions.ipynb).

We rescored lensed TT, EE, BB and TE in microkelvin squared through
multipole 2,508 with the same CPU clipy implementation, identical
nuisance parameters, full Plik TTTEEE, Commander TT and original
SimAll EE, without lensing reconstruction. Across ten matched points
the DISCO minus ABCMB log likelihood ranged from -2.050 to +0.894.
The centered RMS was 0.862. The largest absolute component shifts
were 2.056 (Plik), 0.0140 (Commander) and 0.0116 (SimAll).
The high-ell Gaussian quadratic form lets us integrate its gradient
exactly along the line between the two spectra. RMS signed contributions
were 0.847 (TT), 0.408 (EE) and 0.313 (TE), with partial cancellation.
They cannot be summed as independent errors. The largest absolute
TE difference was 0.00338 microkelvin squared. The control spectra
agreed elementwise with the control on the first T4.

The gap in score is input-dependent. These measurements alone cannot
tell which solver is closer to a converged calculation. They establish
the performance gap at the measured settings. A claim about throughput
at matched accuracy needs independent convergence checks.

## What the T4 trace reveals

[Device trace summary](profile.json) · [Aggregation code](device_trace.py)

We traced a separate call to the ABCMB FP64 perturbation stage at the
first warm pair. The trace has 542,184 timed device events over 8.961 s.
The union of their intervals is 7.899 s, or 88.2% of the span. Some
249,918 events (46.1%) took under five microseconds. Busy time alone
cannot measure occupancy, achieved FLOP/s or memory bandwidth. It does
bound a scheduling-only explanation. Removing all gaps with unchanged
kernels and no overlap would save at most 1.06 s in this trace.

| Device activity | Count | Sum of durations (s) |
|---|---:|---:|
| input_reduce_fusion_37 | 54,432 | 1.284 |
| Largest batched triangular solve group | 3,024 | 1.033 |
| loop_add_subtract_fusion_19 | 30,240 | 0.679 |
| input_reduce_fusion_4 | 1,512 | 0.559 |
| loop_add_divide_multiply_subtract_fusion_28 | 22,680 | 0.341 |

Many counts are multiples of 1,512. The leading reduction runs 36
times that often, consistent with six implicit stages times six chord
iterations. The original JAX path runs a batched program for each
operation across a slab of modes. A single outer jit still contains
many GPU kernels. The [DISCO-EB kernel](https://github.com/cosmo-sims/DISCO-EB/blob/adb5458e68d74031578db55fc96005b789fc0e00/src/discoeb/solver/_kernel.py#L519-L547)
runs the ODE time loop inside the compiled trajectory and uses
sparse operations. In ABCMB, merely deleting the time attributed to
the largest reduction would leave most of the device time intact.
The [adaptive work estimate](../moments/README.md) also limits what
can be achieved solely by regrouping trajectories. The trace motivates
reducing the number of operations and fusing the work *inside* a step.
No exact percentage of the cross-code gap can be attributed to one
kernel using these measurements.

## Projection is a separate problem

ABCMB computes line-of-sight integrals by scanning 500 output times
and evaluating Bessel functions at the actual distances. The control
uses 200 perturbation modes, 184 for the primary CMB, and 2,496
transfer modes. The reference uses 164 perturbation modes, 600 output
times, 2,664 transfer modes and 125 projected multipoles through
3,400. It builds 621.49 MiB of device operators once.

The [DISCO-CMB projector](https://github.com/cosmo-sims/DISCO-CMB/blob/a21dde0a750245713c901689801c7399f116cef6/src/discocmb/transfer/_projection.py)
uses the distance ratio $s=\chi_*/\chi_{*,\mathrm{fid}}$. For a source
$S$ per unit comoving distance, changing variables to $\chi=s\chi'$
and $k=k'/s$ gives

$$
\Theta_\ell(k'/s) = s\int d\chi'\, S(k'/s,s\chi')\,j_\ell(k'\chi').
$$

The Bessel argument is then independent of cosmology. The tables
can be reused, and the time integral becomes a batched contraction.
The continuous identity is exact. Resampling both axes on a discrete
grid introduces errors and depends on $s$. A differentiable ABCMB
implementation must differentiate both the scaling and the interpolation
weights. It also needs to preserve ABCMB's distinct temperature and
polarization source conventions. No such resampling is included in the
timings for ABCMB.

## Separate precision and placement experiment

The first T4 allocation completed all ABCMB variants and the trace.
We timed four fixed pairs after one warm-up pair. The reduced precision
variants reused the GPU background values. Their columns below include
only perturbation time. Host placement includes both copies, uses
FP64 for the background and leaves the perturbations and spectra on GPU.

| Execution | Mean perturbations (s) | Mean background (s) | Mean total (s) | Max absolute change in Planck log likelihood |
|---|---:|---:|---:|---:|
| FP64 GPU | 8.219 | 3.595 | 14.955 | 0 |
| Mixed Schur | 8.713 | Reused | — | 1.39e-5 |
| FP32 Schur | 6.737 | Reused | — | 1.39e-5 |
| FP64 CPU background | 8.232 | 0.280 | 11.666 | 5.27e-4 |

FP32 Schur arithmetic saved 18.0% of perturbation time. The CPU
background saved 22.0% of complete forward time. They were measured
separately. The FP32 [gradient check](../precision/README.md) warrants
caution. The first host call also incurred new compilations for the
GPU stages. Its timing was 266.3 s, against 283.4 s for the first GPU
call. These totals exclude model preparation. Use `--host-background`
in the staged HMC driver to run background and its four active
directions on CPU. The default is GPU execution.

## Reproduction

Use two separate virtual environments. Install ABCMB from this branch
and the [Planck benchmark requirements](../../README.md) with JAX
0.8.1, CUDA 12 and ijson 3.4.0.post0. Use Python 3.12 and install
[reference.txt](reference.txt) only in the reference environment.
Use fresh paths for both jobs. Prevent CUDA libraries from the first
environment entering the second process.

The first attempt at the reference failed because the CUDA 13.3
toolchain emitted PTX 9.3 and a CUDA 12 linker only recognized PTX
through 8.8. We retained the ABCMB measurements and repeated the FP64
control alongside the reference on a second T4 using CUDA 13 for DISCO.
JAX 0.8.1 lacks the `wrap_negative_indices` keyword used by DISCO-CMB
1.1.0, so the reference uses JAX 0.10.2. The hardware, physical inputs
and output convention are matched. The two software stacks differ.

From `research/planck` use the ABCMB environment for the variant run.

```sh
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
python hmc/forward/abcmb_forward.py variants/abcmb --host --profile profile
python hmc/forward/device_trace.py profile variants/profile.json
```

On the same machine for both programs, use the isolated reference
environment for the first command and ABCMB for the others. The
reference reads the reionization redshifts from the variant run.

```sh
env -u PYTHONPATH "$REF_PYTHON" hmc/forward/disco_reference.py variants/abcmb/inputs.npz paired/disco
python hmc/forward/abcmb_forward.py paired/abcmb --control-only
JAX_PLATFORMS=cpu python hmc/forward/compare.py variants --paired paired --data data --output measurements.json
JAX_PLATFORMS=cpu python hmc/forward/response.py paired/abcmb paired/disco --data data --output response.json
```

The [baseline source](https://github.com/irosphis/ABCMB/commit/2fe7d90958e7d5b9eae0382f3519e7325823f1ed)
predates the reference environment fix. The paired run used this tree
with two changes, CUDA 13 for the reference and skipping the two
reduced precision calls in the ABCMB control. The current control flag
performs that selection.
