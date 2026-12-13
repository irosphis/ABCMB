# Compact chord solves for the multipole hierarchies

This experiment compares two FP64 implementations of the same fixed-iteration
Kvaerno5 update. See [the measurements and derivation](RESULTS.zh.md).
The new option is off by default. It requires the existing scalar-species
layout, the full Jacobian and chord stages. The model checks the coupling
pattern before integration and monitors unexpected entries during integration.
Do not enable the option for new species without checking their hierarchy.

## Reproduction

Use the [parent environment, ESA checksum and data instructions](../README.md).
Run these commands from `research/planck` in a clean working directory.
The profiling scripts use `out/` and `profile/`. Move previous outputs aside
before running a new experiment. Install `ijson==3.4.0.post0` to reduce JAX
traces. CPU commands assume the pinned JAX version with FP64 enabled.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset CLIPY_NOJAX
(
  export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
  python schur/inspect_layout.py
  python schur/validate.py
  python check_grid.py --output cpu-original
  python check_grid.py --schur --output cpu-schur
  python schur/isolate.py
  python schur/isolate.py --radial direct
  python schur/isolate.py --radial series
  python schur/radial.py
  python schur/endpoint.py
  python schur/compare_radial.py
)
```

The layout script samples 154 physical Jacobians. The validation script solves
the same linear systems at three step sizes and checks backward errors.
The grid check compares six directions with central differences at two scales.
The attribution experiment additionally enables the derivative of the time-grid
origin and separates three contributions to the spectral discrepancy.
Each radial experiment runs in a separate process. Direct mode bypasses the
custom radial JVP. Series mode uses the small-argument expansion of the
quadrupole inside the first interpolation cell. Neither changes the sampler.

```bash
export JAX_PLATFORMS=cuda,cpu
python schur/bench.py
python schur/read_trace.py
```

The microbenchmark uses the CPU-generated `layout.npz`. It rotates the order
of the implementations across 12 measurements, each with 24 repetitions.
It includes an experimental Pallas kernel for comparison. The standard
solver never imports Pallas. The profiler runs after timing. Its optional
trace reader requires working CUDA profiling support.

Run each sampler in a fresh process with a separate compilation cache.
The defaults use the same seed, two chains, three two-round blocks, full
Planck Plik TTTEEE, Commander TT and original SimAll EE.

```bash
JAX_COMPILATION_CACHE_DIR="$PWD/cache/schur" python sample.py scan \
  --chunk 101 --label schur --options '{"map_chunks":true,"hierarchy_schur":true}'
JAX_COMPILATION_CACHE_DIR="$PWD/cache/original" python sample.py scan \
  --chunk 101 --label original --options '{"map_chunks":true}'
```

For separate synchronized stage timings, run `TRACE_SLAB=0 python schur/components.py`.
To profile the first 101-mode slab, use a fresh directory for traces, omit
`TRACE_SLAB=0`, then run `python schur/read_trace.py`.
The stage timings include extra synchronization. Use the paired sampler
times for the speed comparison. Five sampling rounds are only a regression test.

## Outputs

- `measurements.json` contains CPU errors, kernel counts and time shares,
  repeated algebra timings, synchronized scan times and the CPU replay checks.
- `attribution.json` contains relative L2 norms in TT, TE, EE order.
- `radial-results.json` compares the original, direct and first-cell EE derivative tests.
- `endpoint.json` and `radial.json` contain comparisons with SciPy.
- The private run archive retains the exact scripts, runtime dependency locks,
  input hashes, synchronized telemetry, all trial spectra, component scores and
  checkpoints. Neither data files nor credentials are included here.
