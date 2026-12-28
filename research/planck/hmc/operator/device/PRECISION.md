# Selectable precision for parallel cyclic reduction

[Kernel](lanes.cu) | [Allocation and host checks](pcr-precision.json) |
[Device experiment](../../forward/evolution.py)

The default is FP64. The optional `--pcr-precision` choices require the
warp solver and imply `--register-factors`. The name refers only to
parallel cyclic reduction (PCR). All choices retain double precision
for the four-dimensional feedback reduction and pivoted inverse, final
corrections, ODE states and error controller. Projector precision is a
separate setting.

| Setting | Tridiagonal reduction and four response columns | Stage right-hand sides |
| --- | --- | --- |
| fp64 | FP64 | FP64 |
| mixed | FP32 | FP64 |
| fp32 | FP32 | FP32 |

The level coefficients are computed once per factorization and reused by
all stage solves, including tangent solves. A roundoff change can alter
the sequence of adaptive time steps. In particular, a small spectrum
difference cannot certify gradient accuracy near fluid transitions.

## Host sensitivity study

Two fixed Planck points used all 200 modes, 500 saves and aligned
Rodas5P. A serial C++ implementation of the same PCR topology was used
to isolate the arithmetic choices. Its feedback sums occur in a different
order from CUDA. The four letters below refer to the factorization,
stage solve, correction and updated state respectively. The last three
experiments are diagnostic only. Each history was projected with the
native moving radial prescription and full angle FP64 lensing. Cobaya
scored Plik TTTEEE, Commander TT and the original SimAll EE. The two
baseline scores and all differences are in the linked file. No SimAll
bin changed for these two points.

| Arithmetic | Maximum absolute change in total log likelihood |
| --- | ---: |
| fddd (mixed) | 0.0000752 |
| ffdd (fp32) | 0.000511 |
| fffd | 0.00127 |
| dddf | 0.000279 |
| ffff | 0.000603 |

A separate check compiled the generated warp kernel in a host harness
with synchronized lanes. Eight representative mode runs completed all
saves. Per-column relative history norms against register FP64 were
below 1.86e-6 for the primal and the four tested directions. These are
selected mode checks. The JSON also records NVRTC sm_75 allocations.
For example, the forward Rodas5P factor-and-solve FP32 build uses 130
registers per thread, versus 160 for mixed. Register counts alone
cannot predict throughput.

Run the full GPU comparison from research/planck with the repository
root, this directory and hmc on PYTHONPATH. Use JAX_ENABLE_X64=true
and JAX_PLATFORMS=cuda,cpu. Analyze in a separate CPU JAX process with
the Planck data and the precomputed CLASS control.

```bash
python hmc/forward/evolution.py results/evolution --differences
JAX_PLATFORMS=cpu python hmc/forward/evaluate_variants.py results/evolution \
    --data "$PLANCK_DATA" --control results/class --out results/evolution.json
```
