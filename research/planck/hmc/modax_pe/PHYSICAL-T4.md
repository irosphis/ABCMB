# Where the remaining T4 cost comes from

[Measured record](physical-t4.json) · [Raw data](https://drive.google.com/file/d/1M15H9b4pq3I_nymTlK4xZjHa8Enzg6XB/view) ·
[Earlier runs](MATRIX.md) · [DISCO inputs](DISCO.md) · [Physical and algorithmic differences](ARCHITECTURE.md)

## Matched input, different theory implementations

We measured the fork at
[5ec675f](https://github.com/irosphis/ABCMB/tree/5ec675f0768931b872622a3b6147a2c28923709e)
on one Tesla T4. The six batches each contain eight cosmologies and
their 21 nuisance parameters. These are **proposal costs**. They include
Plik TTTEEE, Commander TT, SimAll EE and priors with lensed spectra and
no extra reconstruction data. The gradient call returns the six spectral
derivatives and smooth force. The secant used for proposal comparisons
is a separate diagnostic. A full split HMC move also needs the FP64
endpoint, the Metropolis decision and any conditional update.

The table gives synchronized mean seconds per batch over the last four
of six overlapping batches. The previous DISCO run was on the same
model of GPU in another allocation. It receives the reionization
midpoint and its response externally. The species and approximation
switches, integration weights, projection grids and lensing prescription
differ. This experiment does not time a DISCO Markov chain.

| Implementation | Value | Joint | Joint evolution | Joint projection | Joint score |
| --- | ---: | ---: | ---: | ---: | ---: |
| DISCO conditional reference | 0.11784 | 1.09081 | 0.90713 | 0.12974 | 0.05370 |
| ABCMB physical proposal | 0.42881 | 2.83008 | 2.10688 | 0.61819 | 0.03503 |

* Value evaluation takes 3.64 times the reference. Of the 0.3110 s
  extra, 0.1897 s is projection and 0.1064 s is evolution.
* Joint evaluation takes 2.59 times the reference. Of the 1.7393 s
  extra, 1.1997 s is evolution and 0.4884 s is projection. Even if we
  could match the DISCO evolution time exactly, the overall call
  would still cost about 1.63 s with the other stages held fixed.
* Preparing four pairs on two CPU workers took 1.443 s per joint
  batch. A look-ahead queue hid nearly all of it, leaving a mean
  0.0021 s wait and 0.0649 s device transfer in the steady batches.
  The first call and short runs still pay for filling that queue.
  Reordering these independent batches preserved all checked outputs.

The previous ABCMB measurements were 0.550 and 3.217 s. The current
path uses a coloured Jacobian, unrolled Rodas5P stages, the early
compact system, selected dense output, delayed optical-depth direction,
four-point integration cells, panelled Saha corrections, two radial
families, FP32 wave products, tile-local spectrum reduction, blocked
Limber interpolation and a shared angular response. These changes
were combined. The differences between allocations cannot attribute
the savings to a single feature.

## Cost outside steady execution

After model setup, first calls including compilation took 195.74 s for
the value and 429.19 s for the joint solve. Serial calls over all six
batches took 4.060 and 22.429 s. Overlap including fill and drain took
2.809 and 17.788 s. Sampled peak board memory through the main
comparison was 9,183 MiB. Cold compilation matters more than the
steady-state speed in a short run.

## Numerical differences

The full-angle double control and the mixed calculation are evaluated at
the same 48 points. The adaptive paths of a value-only and a differentiated
solver can differ. Report both. The spectral columns are maximum absolute
changes in bandpower in square microkelvin, so that zero-crossings of TE
do not inflate the comparison.

| Pass | TT | TE | EE | Max absolute log-likelihood change | Centered RMS | Changed lowE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Value | 0.13145 | 0.00907 | 0.00216 | 0.06991 | 0.02541 | 0 |
| Joint | 0.25185 | 0.01433 | 0.00219 | 0.11628 | 0.04259 | 0 |

The relative change of the **scaled six-coordinate** force with the
lowE secant was 4.73% at the median and 18.97% at the 95th percentile.
In the **27-dimensional whitened coordinates** of the
[16-chain control](GRID-KICKS.md) the relative changes were 0.92% and
1.22%. The latter denominator includes nuisance forces. With step
length 0.58, the absolute change in the momentum kick had median
Euclidean norm 0.02768 and 95th percentile 0.03031. Neither statistic
bounds the accumulated orbit error. A separate CPU Cobaya process
rescored the 96 mixed skies to within 4.10e-12 per component using
the shared clipy library.

## Incomplete ordering experiment

The [isolated rerun](ORDERING.md) subsequently completed all six variants.

The optional follow-on job was killed with exit 137 while setting up
the fourth variant. There are no paired repeats from that process.
Exit 137 alone does not identify an out-of-memory kill. The process
had already compiled the native, directed and anchored variants.
The GPU record does not measure the compiler's host memory. The revised
launcher stages compilation in short-lived processes. See the
[compiler protocol](PREBUILD.md) for how the new path is measured.

Reproduce the original command in the environment of [the previous
comparison](MATRIX.md). The analysis explicitly reports missing probe
results and requires both main schedules to be complete.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline "$WORK/positions.npz" 4 0 6 single off off off off off bessel bounded panels response off float32 selected reduce storage
python -m modax_pe.compare_pipeline out "$BASE/out" comparison.json --modes single --completed-probes
python -m modax_pe.kick_error "$DATA" "$WORK/positions.npz" "$BASE/out/forcesdouble" out/pipelinesingle trajectory.json --dt .58 --chains 16 --metric run/comparison-metric.npz
```
