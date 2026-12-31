# Stage physical kernels outside the measurement process

[Motivating interruption](PHYSICAL-T4.md) · [Driver](pipeline.sh) ·
[Builder](prebuild.py) · [Launch layout](reader.py) · [Host measurements](prebuild-host.json)

[Completed six-way T4 measurement](ORDERING.md)

## Lifetime of compiler state

The six-way ordering study used to compile all variants inside the
process retaining two thermal models, the JAX executables, optical
tables and pilot results. An exit with signal 9 in that process
prevented collecting most of the paired measurements. The earlier
host cgroup counter did not cover the entire workload. There is no
kernel OOM report in the archived data.

The optional `isolated` schedule starts a short-lived process per
variant **before** building the pilot. It produces the value kernels
and all six joint variants under the same modax 0.9.0 overlay. Each
process releases its compiler working set before the next starts. Only
the library's private content-keyed cache crosses the process boundary.
The library still owns the launch ABI, precision, device targeting and
code generation. No executable data belongs in a result archive.

The early regimes share one kernel. The 34-state and 7-state intervals
each have their own reader. The same launch-plan function describes
the number of copies, active columns, coefficients and parameters
for staging and on-device inspection. The runner records build times,
cache hit and miss counts, process maximum RSS on Linux, and SHA-256
digests of the three GPU images per compiler. The measurement process
independently inspects cache counters after loading the actual kernels.
Summing stage times with the main worker duration is essential for
cold-start accounting.

## Offline check

The most complex variant combines directed elimination, anchored
sensitivity clocks and in-place stage storage. On a Linux host it
produced the following SM75 images. Repeating the call in another
process with the same private cache yielded identical image hashes.

| States | Image bytes | Uncached seconds | Cached seconds |
| --- | ---: | ---: | ---: |
| 100 | 1,058,344 | 169.707 | 1.159 |
| 34 | 532,584 | 76.401 | 0.112 |
| 7 | 238,696 | 29.423 | 0.104 |

The two calls took 275.53 and 1.37 s excluding interpreter startup.
Process peak RSS was 2,223,096 and 423,592 KiB. These observations
measure the compiler and cache only. They do not measure execution
of a physical model, a launch on a T4, or an HMC transition.

## Reproduction

Use the pinned CUDA environment on Linux and a new working directory.
Keep the Numba cache private, since it contains executable code. Use
the offline cache only in this controlled reproduction.

```bash
python -m modax_pe.step_limit staged --step 0.03 --selected-saves --probe-window --probe-directed --stage-storage
export MODAX_TARGET=cuda ABCMB_MODAX_CACHE=1 JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD/staged:$PYTHONPATH"
export NUMBA_CACHE_DIR="$(mktemp -d)"
python -m modax_pe.prebuild together cold.json --offline-sm75
python -m modax_pe.prebuild together warm.json --offline-sm75
```

For the fresh device experiment, use a separate shell and the setup
of [the physical comparison](PHYSICAL-T4.md). The launcher selects
the installed GPU and writes the build records to `out/compile_*.json`.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline "$WORK/positions.npz" 4 0 6 single off off off off off bessel bounded panels response off float32 selected reduce isolated
```

## Reuse across 32-chain value runs

The selected-save SSS endpoint uses a different generator from the ordering
probe. Start with the same locked CPU-hosted CUDA compiler as above and a
fresh private directory, then run

```bash
python -m modax_pe.step_limit staged-sss --step 0.03 --selected-saves
export MODAX_TARGET=cuda ABCMB_MODAX_CACHE=1 JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD/staged-sss:$PYTHONPATH"
export NUMBA_CACHE_DIR="$(mktemp -d)"
python -m modax_pe.prebuild endpoint-sss sss-new.json --offline-sm75
python -m modax_pe.prebuild endpoint-sss sss-reuse.json --offline-sm75
```

With this source digest, the three offline phase builds on the CPU host
took 119.252, 45.761 and 11.203 s (176.217 s in total, excluding Python
setup). The CLI recovered all three identical CUDA image hashes in
1.361 s. Compare [cold records](sss-cold.json) with
[CLI reuse](sss-prebuild.json). These numbers measure compilation or
cache lookup only. They do not measure ODE execution, JAX compilation,
or an improvement to the solver algorithm.

Use `ABCMB_KERNEL_CACHE_DIR` to point the GPU launcher at the same private
cache on a compatible T4 installation. Set `NUMBA_DEBUG_CACHE=1` to check
actual hits. The JAX computations still compile on the device host.
This cache can execute arbitrary code. Only use your own locally generated
files, transferred privately with integrity checks. Never consume a
third-party cache. The repository contains only the records.
