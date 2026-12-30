# Host memory across live response builds

[Worker](run_split.py) · [Program lifetime](bounded_build.py) ·
[CPU replay](build_replay.py) · [Optical proposal](TAU-KICK.md)

## Failure mechanism

The live optical proposal has three distinct derivative workloads.
The initial metric needs all six spectral columns, including four ODE
directions. Subsequent kicks use the optical and primordial columns
only. MH evaluation needs the full value and original SimAll table.
The split worker separately measures the stand-alone force and endpoint
before compiling an outer scan. Compiling the last program in a process
that still has the earlier traces can exceed a small host's memory
budget even with spare GPU memory.

One 16-chain T4 preflight at `216592e5` (seed 199759, packed FP64
endpoint) took 2.962 s per warm stand-alone optical kick and 4.289 s
per warm endpoint. Neither number is a sampling round. The scan
compiler then encountered sustained file-backed page faults on a
12,975 MiB host with no swap. These two samples are from the same
worker, taken from Linux process status, stat and I/O counters.

| Elapsed worker s | CPU s | Major faults | Bytes read from storage | Anonymous KiB |
|---:|---:|---:|---:|---:|
| 2,759 | 1,435 | 1,046,105 | 123,976,404,992 | 11,304,568 |
| 3,073 | 1,458 | 1,266,061 | 151,058,432,000 | 11,304,640 |

During these 314 s the worker received 23 CPU s, faulted about
700 pages/s and read another 27.08 GB. The board samples during
the stall reported 9,431 MiB allocated and 0% GPU utilization
in all 6,589 records from the slow-compile warning to termination.
The worker was stopped after 28 minutes past that warning, with no
scan executable and zero completed rounds. This failed attempt cost
1.20 Colab units and contributes no posterior draws.
This is a host compilation bottleneck. The counters alone cannot identify
which compiler owns the anonymous pages.

## Schedule

`--bounded-build` is opt-in for live split workers. The two production
background calls are compiled explicitly for two x64 CPU rows, each
with its original static flags. Only these CPU executables need to
survive. A direct call to the compiled pair preserves the original
Equinox JIT boundary, including static output metadata. The worker
still evaluates each new physical pair. It does not reuse backgrounds
or gradients from other cosmologies.

After the pilot has saved the metric and contractions, and again after
the stand-alone diagnostics, the driver verifies that the producer
queue is empty, waits for JAX effects and releases process-wide JAX
caches. It collects unreachable objects and requests an allocator trim
on systems that support it. This is restricted to a dedicated process.
The two retained CPU programs, dynamic GPU tables, score, rate data,
key and chain state remain live. The scan and the reverse audit use
the same transition functions as before.

The report records Linux resident and high-water KiB under
`build_releases` and `scan_build.host_KiB`. High water is cumulative.
Neither resident memory nor the peak is a VRAM measurement.
The explicit releases may cost compilation time and do not impose a
hard cap on any one executable.

~~~bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.build_replay \
  positions.npz bounded-host.json
python "$HMC/modax_pe/physical_run.py" optical "$WORK" \
  --bounded-build --positions positions.npz --install
~~~

## CPU replay

[Recorded output](bounded-host.json) uses JAX 0.8.1, x64 and the physical
ABCMB thermal functions. The template pair is excluded. The first
held-out pair follows one release, and the second follows two. The
shape, dtype and byte digests of values, four-direction responses and
single optical responses matched the original programs on both pairs,
covering 6,482,792 returned array elements. The first release reduced
process RSS from 3,415,596 to 2,118,956 KiB (1.24 GiB). It took 9.52 s,
including cache and garbage collection. The second took 3.72 s.
This isolated check excludes CUDA compilation and the transition scan.

## Live T4 run

Commit `b5b0b5a` finished the same optical schedule, initial positions
and seed using the bounded build on a new T4 allocation. The two
retirements took 11.56 s together.

| Stage | RSS before, MiB | RSS after, MiB | Elapsed s |
| --- | ---: | ---: | ---: |
| Metric pilot (four ODE directions) | 8,727 | 4,145 | 7.13 |
| Isolated proposal and exact score | 6,102 | 4,187 | 4.43 |

Lowering the scan took 29.92 s and compilation took 141.75 s. Cumulative
process high water was 9,254,880 KiB through this build. The GPU session
peaked at 9,431 MiB. The worker finished all 512 rounds for 16 chains
and the 128 reverse paths. The [statistical result](TAU-KICK.md#live-result)
is a separate check. The earlier failed build gives no baseline scan
time. Source revisions and T4 allocations differ.

All FP64 initialization arrays in `initial.npz` matched byte for byte.
Of 35 arrays covering initialization, pilot columns and metric,
18 differed. Mixed pilot columns already differ **before** the first
retirement. Relative L2 differences for the spectra, spectral Jacobian
and gradient were respectively $6.67\times10^{-13}$, $9.27\times10^{-12}$
and $7.90\times10^{-8}$. The largest absolute Plik difference was
$2.13\times10^{-6}$, the original SimAll values were unchanged and
the metric root differed by at most $2.12\times10^{-8}$. This comparison
cannot attribute those differences to the build change.

The sampler returned zero. Its parent returned one when a Colab inline
backend prevented Matplotlib import during subsequent CPU analysis.
[Replaying the saved blocks](RUN.md#recovering-a-completed-run-after-a-plotting-failure)
on CPU recovered the diagnostics. The archive keeps the two exit codes.
