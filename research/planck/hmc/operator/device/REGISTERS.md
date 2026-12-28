# Storage for implicit stages

[Kernel](lanes.cu) · [Trial loop](evolve.cu) · [Benchmark](../../forward/evolution.py) · [Postprocessing](../../forward/evaluate_variants.py)

Pass --register-factors with the warp solver. It is off by default.
The layout changes apply to both Kvaerno5 and Rodas5P.

## Locality

For one mode, write a stage matrix as $D-UV^\top$ with tridiagonal
$D$ and four feedback columns. The physical row for a lane is fixed for
the complete trajectory. Each parallel cyclic reduction level reads
the neighboring right-hand sides with warp shuffles, while its two
multipliers are consumed only by the originating lane. The reciprocal
of the final diagonal and the four entries of each row of

$$
 D^{-1} U (I - V^\top D^{-1} U)^{-1}
$$

also stay local. Keep those 15 scalars in an unrolled structure in
each lane. Cross-row reductions, the intermediate response matrix
and the pivoted four-dimensional solve still use shared storage.
This saves $15\times103\times8=12360$ shared bytes per block.
Forward kernels can also reuse smaller scratch arrays, sized for
the larger of factorization and time differentiation. The optional
implementation inlines the per-lane factor and solve. It keeps the
same FP64 equations, trial controller, interpolation and output order.

## Compilation check

NVRTC 12.9.86 targeting sm_75 with C++17 and verbose ptxas reported
these allocations with aligned transitions and descending launch order.
All kernels use 128 threads per block and 512 background knots per unit
of log scale factor. The last column is an upper bound based only on
64 KiB shared memory and 65,536 registers per Turing SM.

| Method | Directions | Storage | Registers per thread | Shared bytes per block | Block upper bound |
|---|---:|---|---:|---:|---:|
| Kvaerno5 | 0 | Shared | 86 | 29248 | 2 |
| Kvaerno5 | 0 | Local | 124 | 13528 | 4 |
| Kvaerno5 | 4 | Shared | 242 | 31456 | 2 |
| Kvaerno5 | 4 | Local | 246 | 19096 | 2 |
| Rodas5P | 0 | Shared | 124 | 30384 | 2 |
| Rodas5P | 0 | Local | 160 | 16264 | 3 |
| Rodas5P | 4 | Shared | 246 | 44200 | 1 |
| Rodas5P | 4 | Local | 253 | 31840 | 2 |

Actual residency and elapsed time depend on compiled register allocation,
the device, block scheduling and trajectory imbalance. The compiler
also reported 64 and 160 bytes of cumulative stack for zero and four
directions respectively. Compiler resource counts do not measure
runtime occupancy.

The CPU block harness ran the generated stage code with C++17,
O3 and contraction disabled. It uses synchronized user contexts to
emulate all 128 lanes. On the first physical input the complete
500 by 25 histories matched the previous shared-storage code bit
for bit in all four cases below, including the saved directions.

| Method | Directions | Mode index | Trials | Rejected | Notes |
|---|---:|---:|---:|---:|---|
| Rodas5P | 0 | 199 | 820 | 65 | Aligned |
| Kvaerno5 | 0 | 102 | 498 | 29 | Forced RSA cut at the final time |
| Rodas5P | 4 | 140 | 533 | 11 | Aligned |
| Kvaerno5 | 4 | 140 | 530 | 10 | Aligned |

## Device protocol

From research/planck with FP64 enabled and the standard project paths,
use a fresh output directory on the GPU. Run the analysis on a CPU
with the JAX likelihood environment. The optional --control argument
takes the directory created by reference/control.py for all ten
cosmologies.

~~~sh
JAX_PLATFORMS=cuda,cpu python hmc/forward/evolution.py evolution --differences
JAX_PLATFORMS=cpu python hmc/forward/evaluate_variants.py evolution \
    --data "$PLANCK_DATA" --control control --out evolution.json
~~~

The GPU driver interleaves methods in both orders. For each pair it
compares the unprojected local and shared histories and all solver
counters, then projects and saves each separately. The CPU analysis
reports spectrum and likelihood differences, derivatives of the
smooth factors in proposal units and discrete lowE jumps separately.
The first measurement of every specialization includes compilation.
All subsequent measurements use device synchronization.
