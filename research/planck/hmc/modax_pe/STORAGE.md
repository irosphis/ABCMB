# Reuse the stage storage in the early sensitivity solve

[Implementation](stage_storage.py) · [Measurement record](storage-host.json) ·
[Eight-stage coefficient map](COUPLING.md) · [Earlier T4 comparison](MATRIX.md)

## Algorithm

The native unrolled stages won the seven-way GPU comparison.
They preserve constant indices but use a length-$n$ scratch right-hand
side, followed by copies to and from the stage matrix. With one tangent
per thread and equal factor and state precision, the destination already
has room for both solves. For stage $i$, set $G=I/(\gamma h)-A_n$,
where $A_n$ is the state Jacobian at the start of the attempt. Store

$$
 K_{i,0:n} \leftarrow G^{-1}r_i,\qquad
 K_{i,n:2n} \leftarrow G^{-1}\big(s_i+(\delta A_n)K_{i,0:n}\big).
$$

Here $r_i$ and $s_i$ include all previous-stage combinations and
time-derivative terms. Both substitutions use the same sparse LU
factors. The response of the state matrix depends on the step start
and direction. Its product with the current increment changes in
each stage. Compute its 25 coefficients with Enzyme at stage zero
and keep them in the unused right-hand side buffer across all eight
stages. On a rejected trial, stage zero runs again. The dead primal
part of the rate buffer temporarily holds the coupling product.
Previous increments stay available to the adaptive controller and
continuous extension.

This specialization requires the compact 100-state early ABCMB
system in log time with fixed $k$, one tangent per copy, sparse LU
and equal numeric types. Other cases retain the original modax
solve. Both the coloured Jacobian and its library factorization
remain available. The opt-in change applies to a hash-checked
scratch copy of modax-solvers 0.9.0.

## Evidence and limits

The unrolled CPU FP64 runs use two real Planck positions, 200 waves,
500 source times, 25 physical output channels, four dynamical
derivatives and the selected dense-output path. All 400 mode
histories of the primal and their adaptive counters match bit for bit.
The largest relative L2 difference over the four derivative histories
was $1.11\times 10^{-14}$. The full moving FP64 projection gave identical
component values. The relative scaled six-coordinate force difference
was $1.78\times10^{-14}$. A separate Cobaya replay with the same clipy
backend agreed within $1.37\times10^{-12}$ on all four rows.

| Offline SM75 binary, one early FP32 tangent | Native | In place |
| --- | ---: | ---: |
| Static instructions | 67,776 | 64,432 |
| Local loads | 18,208 | 16,665 |
| Local stores | 9,543 | 8,567 |
| Stack bytes per thread | 19,952 | 19,696 |
| Registers per thread | 255 | 255 |

Static local-memory instructions fell by 9.1%. These counts say
nothing about how often each instruction executes or the latency
of an HMC transition. Both variants still reach 255 registers.

## Reproduction

Use the [host setup](STAGE-FIELDS.md) and the physical input fixture
with the digests in the measurement record. Use a fresh directory
for each overlay.

```bash
python -m modax_pe.step_limit native --selected-saves
python -m modax_pe.step_limit slots --selected-saves --stage-storage
for name in native slots; do
  PYTHONPATH="$PWD/$name:$PYTHONPATH" MODAX_TARGET=cpu JAX_PLATFORMS=cpu JAX_ENABLE_X64=true XLA_FLAGS=--xla_cpu_enable_fast_math=false \
    python -m modax_pe.trial_history dual.npz "$name" --axis log --original-quotients --unrolled
  PYTHONPATH="$PWD/$name:$PYTHONPATH" MODAX_TARGET=cuda JAX_PLATFORMS=cpu \
    python -m modax_pe.interval_code coloured "$name-sm75.json"
done
```

The GPU driver can additionally tag only selected unrolled readers
for storage reuse. The six variants use the same production thermal
schedule and reduced wave quadrature. The last variant combines
directed LU, anchored prefixes and the in-place step. Each variant
occupies each launch rank once in the six measured batches.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline "$WORK/positions.npz" 4 0 6 single off off off off off bessel bounded panels response off float32 selected reduce storage
```
