# Warp-local hierarchy solves and separate recombination histories

[Measurements](lanes.json) · [GPU code](lanes.cu) · [Host benchmark](../../forward/recombination.py) · [Reference algorithm](README.md)

The [first adaptive variant](README.md) exchanges tridiagonal rows in
shared memory and synchronizes the 128-thread block at every reduction
level. No individual tridiagonal chain is longer than 18. Reordering
the 103 physical rows allows all neighboring exchanges within each
32-lane warp. The output layout and physical wavenumbers are unchanged.

| Warp | Contiguous groups |
|---:|---|
| 0 | First massive momentum bin, photon temperature, metric |
| 1 | Second massive bin, photon polarization, fluid corrections |
| 2 | Third massive bin, CDM, baryons, padding |
| 3 | Massless neutrinos, padding |

The four feedback channels still couple warps. Their combined support
has 19 physical indices even after radiation streaming starts. One
warp contracts each channel over those indices for the field and for
the final inverse correction. During factorization one warp handles
each column of the four-column response. The pivoted core is unchanged.
The new scheme changes the order of floating-point sums and reuses one
reciprocal per diagonal row in each reduction level.

## Same-device controls

Alternating kernel execution order on a T4, the synchronized medians
of four warm runs were as follows. Both layouts received the same
precomputed background coefficients on the device, two cosmologies,
200 modes per cosmology and 500 saved times. Neither timing includes
coefficient preparation or projection.

| Kernel | Block reductions | Warp reductions | Speed ratio |
|---|---:|---:|---:|
| Forward | 1.4096 s | 0.8740 s | 1.61 |
| Forward and four directions | 3.9357 s | 2.7640 s | 1.42 |

All 400 trajectories completed. The new controller ran 220,298 trials
including 22,138 rejected trials. Primal output was identical with
derivatives on and off. Compared with the CPU reference, the relative
Euclidean difference over the forward histories was 9.54e-8. The
largest global difference per derivative was 5.90e-6. The worst
individual mode was 0.00111 for the baryon density derivative.
The differentiated kernel uses 230 registers per thread and 31,208
shared bytes per block, compared with 174 registers and the same
shared storage for the control. The new kernel is still sensitive to
occupancy and double precision throughput.

## Per-cosmology recombination

A vectorized loop with independent stopping times continues until all
members finish and masks updates of the finished members. This can
be costly for recombination histories with large buffers. The opt-in
host path uses `lax.map` over cosmologies for HyRex only. It retains
vectorization over the four tangent directions and uses the original
HyRex equations, controller and time samples. The measurements isolate
the effect of this scheduling change. They do not separate the cost of
masking, storage traffic and vectorization inside the compiler.

On an AMD EPYC 9V74 CPU in a four-vCPU environment the mean of four
warm paired backgrounds fell from 2.262 to 0.521 s including derivatives,
and from 0.160 to 0.148 s for forward computation. The maximum relative
norm change across the warm background derivative trees was 1.03e-12.
The largest elementwise difference divided by one plus the magnitude
of its reference value was 1.07e-6. The timing does not include a GPU
transfer. Scheduling can differ on other CPUs and at larger batch sizes.

## Commands

Use the [adaptive setup](README.md) and the code at
[955ed5d](https://github.com/irosphis/ABCMB/commit/955ed5dca7711a48b34643461a9407b6bdca54c3)
or later. The standalone comparison uses cuBLAS-independent CUDA
kernels via CuPy. Use the same CPU reference directory as before.

```sh
D=hmc/operator/device
JAX_PLATFORMS=cpu python "$D/bench.py" warp_inputs --warp
python "$D/bench.py" warp_inputs --out warp_gpu --compare
JAX_PLATFORMS=cpu python "$D/audit.py" cpu --gpu warp_gpu > warp_history.json
JAX_PLATFORMS=cpu python hmc/forward/recombination.py host_results
```

The HMC and forward drivers accept `--warp-evolution` and
`--map-recombination`. Both options are off by default.
