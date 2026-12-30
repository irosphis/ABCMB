# Separate host thermal initialization from the perturbation solver

[Model factory](../boltzmann.py) · [Endpoint](../endpoint.py) ·
[Comparison program](initialization.py) · [Recorded hashes and times](startup-host.json)

## A dependency in the native driver

The fixed-iteration Kvaerno5 solver needs a structural analysis of its
Jacobian before tracing. The prepared ABCMB model builds a full background
for the reference cosmologies, probes the perturbation matrix and stores
a block layout. The native path still does this.

The [stored-response worker](PILOT-BANK.md) only calls the external
modax Rodas5P integrator. That integrator uses its own static sparse
pattern. Its input adapter constructs initial conditions, clocks, the
background reader and observation times. It never enters the Kvaerno5
stepper. Computing the native matrix layout in that process therefore
repeats background work that no integration consumes.

Device placement also depends on whether the native structure is set.
For the external worker, the background stage executes on CPU 0 in
pairs. The shard callbacks in the pinned ABCMB code are identity maps
for both values and directions. They prevent a transfer to the default
accelerator between HyRex and the remaining CPU background. The host
bridge checks the output leaves and transfers the completed arrays.
No dummy Jacobian or synthetic reference cosmology is installed.
The native evolution entry and the separate CUDA endpoint reject
an external-only producer. The specialized mode requires the mapped
fixed-helium background.

## What changed on real inputs

Use the first 16 distinct physical rows of the frozen 384-position
fixture. Run the ordinary and external initializations in separate
processes, with independent empty JAX caches for each measurement.
Two runs request only values, two request the value and the four
dynamical directions. The encoder sends a table, start times, cut
times, initial fields and moving sample times to the perturbation
integrator. On all eight pairs in each comparison the complete
background, all five arrays and their joint hashes match byte for
byte. Every leaf was checked for finiteness and CPU placement.

| CPU request | Model ordinary | Model external | Through first encoded pair, ordinary | Through first encoded pair, external |
| --- | ---: | ---: | ---: | ---: |
| Values | 116.82 s | 5.27 s | 180.52 s | 72.08 s |
| Values and four directions | 143.53 s | 6.44 s | 289.22 s | 147.07 s |

These are cold observations on a shared AMD EPYC 9V74 host with a
four-core quota. They exclude Python imports, the GPU, likelihood,
sampler and data installation. CPU compilation overlapped independent
CLASS processes. The model-only interval excludes compiling the actual
thermal producer and can exaggerate the relative gain. There is no
per-transition reduction in the number of physical integrations.

## Replay

Use the physical HMC environment with the `hmc` directory on
`PYTHONPATH` and the same `positions.npz` as the stored-pilot run.

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MODAX_TARGET=cpu
export XLA_FLAGS=--xla_cpu_enable_fast_math=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for tag in value dual
do
    mode=()
    if [ "$tag" = dual ]; then mode=(--dual); fi
    JAX_COMPILATION_CACHE_DIR="$PWD/$tag-native" python -m modax_pe.initialization \
        positions.npz "$tag-native.json" "${mode[@]}"
    JAX_COMPILATION_CACHE_DIR="$PWD/$tag-external" python -m modax_pe.initialization \
        positions.npz "$tag-external.json" "${mode[@]}" --external --control "$tag-native.json"
done
```

The production driver selects the external-only setup when a verified
pilot is used with the independent modax endpoint. Other drivers keep
the original preparation. The first endpoint is still a new FP64 solve.
