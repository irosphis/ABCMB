# Emitting CMB observables at the ODE save point

[Reader](source_moments.py) · [Isolated overlay](source_store.py) ·
[Host comparison](physical-save-host.json) · [SM75 images](source-sm75.json) ·
[Earlier wave tiles](SOURCES.md)

## Moving a linear observation into the integrator

The earlier tile boundary first produced a compact state history and
then converted the tile into physical sources. The new scalar reader
applies the observation to each dense interpolant **before** storing
it. For fixed background $b$, parameters $p$, wave number $k$ and
physical observation time $t_i$ this is a matrix action

$$
 Z_{ik} = M(k,t_i,b,p) U_k(t_i),\qquad
 Z=(A,B,C,P,\delta_m).
$$

The first four entries feed the [line-of-sight sources](../projection/CHANNELS.md).
They are interpolated in wave number before applying
$T_0=A+B/q^2$, $T_1=qC$, $T_2=s_{\rm pol}P$ and $E=\sqrt6 P$
at transfer wave number $q$. Applying those factors before interpolation
would give a different quadrature. The last entry supplies linear
lensing, including the high-frequency modes and the observer endpoint.
The other four entries vanish at that endpoint by convention.

The background supplies 34 FP64 scalars at each moving output time.
Two 17-column rows per time are appended to the coefficient table,
shared by all 200 modes of a cosmology. The ODE cursor still uses the
original integration rows. The observer gathers active moments from
the dense state and inactive ones from frozen parameter slots.
Preserve the parameter indices used by the RHS. The streaming
substitution applies for $t_i>t_{\rm RSA}$ and uses the matter-only
metric before recomputing the radiation contribution to the metric.
Duplicate phase boundary slots, clipped times and integration-only
endpoints never contribute an extra physical observation.

The kinetic, fluid and streaming save buffers now have five columns
instead of 22, 16 and 7. The assembled compact history had 25.
At 500 output times, the assembled value array shrinks from 40 to
8 MB per pair, or from 320 to 64 MB per 16 rows. These are logical
array sizes. Actual peak memory also includes the new weights, other
solver buffers and compiler reuse.

## Numerical checks

The [two-row comparison](source_replay.py) checks the direct saves
against a separate compact-state solve and ABCMB's normal table
reader. It also evaluates the scalar expression outside the kernel.
Across 400 mode trajectories and 200,000 observations the phase work
counts and solver status matched. The largest relative channel
$L^2$ discrepancy was $7.62\times10^{-15}$ or smaller.

The replay calls ABCMB's own optical integrals and linear lensing.
The relative $L^2$ errors for lensed TT, TE, EE and BB were
$2.42\times10^{-15}$, $4.89\times10^{-15}$,
$1.74\times10^{-16}$ and $1.35\times10^{-13}$. The maximum
absolute TE difference was $1.65\times10^{-14}$ or smaller in the
recorded spectrum convention. The maximum absolute changes of the
log likelihoods were $4.01\times10^{-11}$ for full Plik TTTEEE and
$5.69\times10^{-14}$ for Commander TT or smaller. Raw SimAll EE
and the prior were unchanged. No lensing reconstruction was included.
These two evaluations test a change of representation at fixed
physics. Their scope excludes posterior convergence and independent
accuracy relative to CLASS.

## Held-out batches on CPU

The [16-row host replay](physical-batch-host.json) reconstructs the
same five outputs with both arms. It uses the 72-group position file
from [the optical comparison](PRIMARY-REPLAY.md). The first group
includes compilation. A further 12 groups alternate the execution
order. Both arms solve the same 200 modes and 500 saves per row.
All phase work counts and validity checks matched for the 208 rows,
with maximum relative channel error below $7.69\times10^{-15}$.

| FP64 evolution through sources on AMD EPYC 9V74 | Compact then observe | Direct |
| --- | ---: | ---: |
| First call including compilation, s | 355.77 | 279.24 |
| Median of 12 warm groups, s | 13.975 | 12.187 |
| XLA temporary estimate, bytes | 1,283,397,968 | 261,564,352 |
| XLA result, bytes | 64,204,824 | 64,204,824 |

The paired median speed ratio is 1.155 with 10 wins in 12 groups.
Resampling pairs with replacement 10,000 times (NumPy seed 20519)
gives a percentile interval of 1.089–1.377. The host was shared with
other compilation jobs. The figures describe the measured workload
and scheduling variability. Temporary estimates exclude external
allocations. Device execution requires separate measurement.

## GPU code generation

The [offline compiler](source_images.py) builds FP64 images for
compute capability 7.5. It runs no GPU timing. All six kernels use
255 registers per thread. This preliminary result is consistent with
the live stiff solver state continuing to dominate register pressure.

| Phase | Stack bytes per thread, compact to direct | Static instructions, compact to direct |
| --- | ---: | ---: |
| Kinetic | 13,936 → 13,872 | 65,016 → 66,024 |
| Fluid | 5,264 → 5,216 | 28,824 → 29,808 |
| Streaming | 1,304 → 1,352 | 15,992 → 16,768 |

The output traffic reduction comes at the expense of more in-kernel
arithmetic and additional coefficients. The [batch replay](source_batch.py)
compares complete evolution through the same five outputs in both
arms, alternating order on held-out groups. It excludes thermal
preparation, projection and scoring. Times in the small Planck replay
include concurrent compilation on the host and are unsuitable for
a speed claim.

## Reproduction and limits

Use the [pinned environment](RUN.md), [positions](PRIMARY-REPLAY.md)
and the directory containing the Planck baseline data. Create a fresh
private copy of modax 0.9.0. The generator change is reversible, checks
the expected source layout and leaves the installed package untouched.
The current branch accepts value-only FP64 compact scalar evolution
with the fixed linear lensing convention. For fresh derivatives use
the existing [moving-time sensitivity path](SOURCES.md).

~~~bash
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu MODAX_TARGET=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m modax_pe.source_store local
export PYTHONPATH="$PWD/local:$PYTHONPATH"
python -m modax_pe.source_replay physical-save-host.json --data "$DATA/baseline" --repeat 4
python -m modax_pe.source_batch positions.npz physical-batch-host.json --groups 12
MODAX_TARGET=cuda python -m modax_pe.source_images source-sm75.json
JAX_PLATFORMS=cuda,cpu MODAX_TARGET=cuda python -m modax_pe.source_batch positions.npz physical-save-t4.json --groups 12
~~~

Pass `--time-panels out/time-panels-t4.json` to the batch replay
to run a second pass through the same groups and measure the
[projected optical integral](../projection/TIME-PANELS.md). This
preserves the separate timing and memory record for physical saves.

## T4 decision

Keep the compact reader for inference. The [strict replay](physical-save-stop.json)
stopped on its first batch. All six generated images loaded from a private
SM75 cache. A [separate diagnostic](physical-save-t4.json) repeated the
first discrepancy, then recorded the other 12 groups. This execution
requires `--diagnose-work`. It still aborts on incomplete integration,
nonfinite output or a nonzero observer. It leaves the quality flag false
and selects the **compact** reader for the independent optical benchmark.

* Out of 41,600 cosmology and wave combinations including the cold group,
  1,291 changed the adaptive step counts. First changes in the four stages
  were 0, 0, 377 and 914. The largest relative L2 error over the five
  channels and all groups was 1.074e-6 in velocity. The limit was 1e-9
  with identical adaptive work.
* Applying both readers to the **same** last compact history gives a
  maximum relative L2 difference of 7.78e-15. This separates reading an
  interpolant from generating it in a changed device program. It does
  not identify a particular compiler transformation. Matching step
  counts alone cannot establish identical accepted times.
* The compiled temporary estimate falls from 931,734,944 to 550,968,448
  bytes. The warm median falls from 905.76 to 870.57 ms for 16 (paired
  ratio 1.041, 11/12 wins). This timing has different adaptive work and
  is excluded from the stage speed figure and the sampler. No claim
  about the Planck impact of the fused reader follows from the optical
  experiment.
