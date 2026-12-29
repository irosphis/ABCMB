# Physical FP64 end states and moving-output derivatives on the T4

[Measurements](endpoint-t4.json) · [Double-precision compiler](DOUBLE.md) ·
[Paired radial evaluation](../projection/DEBYE.md) · [Moving outputs](MOVING-SAVES.md)

## Two different workloads

At [7938ff2](https://github.com/irosphis/ABCMB/tree/7938ff2bc1c95233a6e4e7efb29f7b58807c74b6)
we used one Tesla T4 to evaluate 16 distinct physical Planck positions
before the first transition. The split proposal uses direct physical
sensitivities. Acceptance requires **values only**. These two calls can
use different batch sizes because only one stores the tangent histories.

The CPU child process generated FP64 modax images for 100, 34 and 7
active variables in 197.19, 60.65 and 22.81 s. The parent loaded these
in its CUDA context while retaining an FP32 Enzyme compiler for the
force calls. The primary and comparison grids all have 200 modes,
500 requested samples and the full moving FP64 lensing prescription
for the endpoints. The full likelihood uses Plik TTTEEE, Commander TT
and tabulated SimAll EE. It excludes reconstruction.

## Endpoints at the same input

Synchronized seconds per group of eight, excluding first calls. The
two groups are listed separately. Each integration receives the same
physical input buffers. Timings omit preparation of those buffers and
the downstream scores. Projection is timed on the same histories when
comparing radial algorithms. The narrow control runs two groups of
four with the same total work.

| Task | First group | Second group | Mean |
| --- | ---: | ---: | ---: |
| Cooperative CUDA integration | 1.7310 | 1.7307 | 1.7308 |
| modax integration in two groups | 1.1606 | 1.1735 | 1.1670 |
| modax integration in one group | 0.6785 | 0.6891 | 0.6838 |
| Direct tail, CUDA histories | 3.3187 | 3.3264 | 3.3225 |
| Direct tail, modax histories | 3.3266 | 3.3204 | 3.3235 |
| Paired Debye tail | 1.4283 | 1.4527 | 1.4405 |
| Same polynomials, packed coefficients | 1.3347 | 1.3540 | 1.3443 |

Joining the modax integrations improved throughput by 1.71 times.
All corresponding states and adaptive counters agreed bit for bit.
The unaltered cooperative CUDA solver remains an independent control.
Replacing its integration and direct tail by the joined modax
integration and paired tail changed the sum of these stages from
5.053 to 2.124 s. This 2.38-fold improvement excludes the likelihood,
proposal gradients, initialization and foreground refreshes.

With both groups and the actual HMC target, the median of two warm
FP64 endpoint evaluations was 4.6054 s per 16 positions. The earlier
[CUDA control](GRID-KICKS.md) took 10.2731 s. This comparison includes
backgrounds and likelihoods on separate T4 allocations. The new
sampler's 16 starting spectra agreed bit for bit with the paired
modax control above. The largest component difference on replay in
the sampler was 9.10e-13 or less.

### Accuracy of the change

| Change | Maximum absolute log-likelihood change | Changed SimAll values |
| --- | ---: | ---: |
| CUDA to modax, common direct tail | 0.005081 or less | 0 |
| Direct to paired, common modax histories | 7.57e-11 | 0 |
| Paired to packed, common modax histories | 0 | 0 |
| Two groups to one, common direct tail | 0 | 0 |

Across the 16 positions, the largest absolute TT, TE and EE bandpower
differences between modax with the paired tail and CUDA with the original
tail were 0.006250, 0.001160 and 0.00004155 square microkelvin,
respectively. The maximum absolute TE error divided by the geometric
mean of TT and EE was 5.69e-6 or less, including crossings. The raw
spectral comparison and separate components are in the run archive.
These measurements do not bound a posterior shift.

## Sensitivity calculation at moving times

The same job repeated the differentiated hierarchy on the 16
cosmologies, in four groups of four and alternating execution order.
Integration was in FP32, with the physical inputs and restored
histories in FP64. The two versions use the same coefficients and
grid. Only the order of joining intervals and applying the movement
of the save time differs.

| Four positions | Interval by interval | One correction |
| --- | ---: | ---: |
| Mean warm seconds | 1.10466 | 1.04889 |
| XLA temporary MiB | 1,105.00 | 1,024.15 |

The four paired speed ratios ranged from 1.0487 to 1.0551. The
primal and all adaptive counters agreed exactly. The maximum
absolute sensitivity discrepancy was below 5.69e-14. The decrease
in device temporary storage contrasts with the increase in the
host FP64 experiment. Neither temporary size describes the whole
GPU allocation.

The initial split run retained its preselected paired tail and
interval-by-interval force. Use `--endpoint-sky packed` and
`--merge-saves` for a new run with both changes. The packed layout
reorders existing coefficients. These switches are fixed for an
entire run, including its starting scores and any continuation.

## Reproduction

Use the [stream setup](STREAM.md) with the common pilot positions.
The benchmark invokes both layouts and records the control spectra
and all adaptive counters. Keep `--endpoint-sky paired` for this
comparison.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" stream "$WORK/positions.npz" \
  --split --selected-saves --chains 16 --block 8 --blocks 64 --steps 2 \
  --dt .58 --seed 377819 --wave-tiles 1 --projection shared --width 2 \
  --groups 0 --host-workers 2 --lowe-secant --early-system --late-tau \
  --force-cells 4 --saha-panels --radial-families 2 --bounded-sky \
  --limber-blocks --angular-response --endpoint-sky paired --chain-groups 4 \
  --group-pullback --modax-endpoint --compare-values --compare-saves \
  --join-values --foreground 512 --grid-kicks --prefetch --interleave \
  --wave-precision float32 --reduce-waves
```
