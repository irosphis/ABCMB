# Breaking down the remaining T4 cost

[Paired numbers](bounded-t4.json) · [Time breakdown](https://drive.google.com/file/d/1v8iUXYaOY4nqFOkTWJA26KI1gExihaDw/view) · [Reference configuration](MATCHED.md) · [Execution design](ARCHITECTURE.md)

## Eight positions at a time

These are synchronized calls for **independent** parameters, including
new thermal backgrounds, perturbations, lensed TT, TE and EE, Plik
TTTEEE, Commander TT, original SimAll EE and priors. Reconstruction
data are off. The joint call also computes the smooth physical score.
A likelihood call, an HMC transition and a retained effective draw are
three different units.

Mean seconds for each of four identical batches after two excluded
batches, aligned to the [DISCO comparison](DISCO.md). Times include
only exposed host time when CPU preparation overlaps a preceding GPU
calculation. The two programs have different physical models and
quadratures. DISCO receives the reionization redshift and its
sensitivity free. Measurements use the same Tesla T4 model on
separate allocations.

| Path | Value | Joint | Joint evolution | Joint projection | Joint / DISCO |
| --- | ---: | ---: | ---: | ---: | ---: |
| DISCO, conditional | 0.118 | 1.091 | 0.907 | 0.130 | 1.00 |
| Earlier FP32, moving factored projection | 1.332 | 7.313 | 2.567 | 2.336 | 6.70 |
| FP32, bounded shared projection, serial | 0.969 | 6.093 | 2.416 | 1.510 | 5.59 |
| FP32, same schedule with overlap | 0.648 | 3.934 | 2.351 | 1.465 | 3.61 |
| FP64 evolution, shared mixed projection with overlap | 1.329 | 7.236 | 5.661 | 1.460 | 6.63 |

Of the 2.844 s joint difference between the FP32 pipeline and DISCO,
1.444 s occurs in evolution and 1.336 s in projection. Both merit
work. The shared path uses [two radial families](SKY.md) and streams
projection panels. A reverse-mode projection plus score averaged 1.646 s
against 1.547 s for six output columns in the paired projection probe.
We keep the columns.

## Time scale and accuracy

All six batches including fill and drain contain 48 distinct inputs.
Both main passes finished and serial and overlapping evaluations agreed.
The single-precision joint pass took 35.580 s serial and 25.316 s
overlapped, 4.219 s per batch including fill. A first call includes
the work of compilation and one evaluation, with preceding driver
setup excluded. Board peaks are sampled at approximately 250 ms
over the main pass. The FP64 row still uses mixed optics.

| Evolution | First value, s | First joint, s | Main peak, MiB | Max absolute change in log likelihood | RMS after centering | Smooth relative force, p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 45.99 | 486.06 | 9,255 | 0.0681 | 0.0258 | 10.77% |
| FP64 | 54.29 | 539.03 | 10,099 | 0.00772 | 0.00283 | 0.95% |

Differences are for joint evaluations against the earlier full FP64
ABCMB calculation on the same rows. The force metric uses six scaled
coordinates. The raw lowE score did not change at any of these points.
A separate Cobaya process recomputed 432 saved component rows across
the main and completed optional passes. The largest absolute error
across four components was below 4.55e-12. It shares clipy, so this
checks the interface. Finite samples cannot establish equivalence of
posteriors. These mixed settings are for proposals. Use the same
independent FP64 evaluator at both ends of each acceptance test.

## Where the remaining integration work comes from

Six batches with the full output grid, measuring evolution only.
Count a physical attempt once per cosmology and wave, including rejected
attempts. Count a trajectory attempt again for each repeated primal
needed to carry separate derivative directions. Lane fill estimates
active attempt slots inside a warp and excludes resource limits,
instruction mix, memory stalls and inactive blocks.

| Per-thread system | Mean, s | Physical attempts | Trajectory attempts | Lane fill |
| --- | ---: | ---: | ---: | ---: |
| Union | 2.575 | 5,142,205 | 20,568,820 | 98.2% |
| Early subsystem | 2.410 | 5,142,114 | 20,568,456 | 98.2% |
| State budget | 2.612 | 5,141,367 | 7,664,012 | 94.8% |

Reducing the number of repeated primal solves alone lost time. Limiting
active states lowered the estimated number of off-diagonal solve
products from 96.74 to 80.10 billion and improved runtime by 6.4%.
Different FP32 operation orders changed some adaptive counters. The
early path changed the log likelihood by at most 0.00788 versus union.
The [matrix and stage body](AFFINE.md) and [coupling](COUPLING.md)
address the work inside an attempt.

## Reproduction and partial probes

Solver revision `eb15317cdfd9293c72b3b4d73468b4a5679ac092`, same
positions and packages as [the matched run](DISCO.md). Use the current
analysis scripts. Both processes lack a successful final completion
record. The additional FP64 tail probe failed allocating 3.60 GiB after
the main outputs were written. The T4 allocation disappeared during
the FP32 dynamics probe. The last snapshot has no completed timing for
it. Source emission was not reached. No estimates replace those data.
The opt-in completed-probe reader lists interrupted probes that started
and requires both main schedules. The default reader remains strict
on incomplete probe data.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline "$WORK/positions.npz" 4 2 6 "double single" regimes optics dynamics paired sources bessel bounded
python -m modax_pe.compare_pipeline out "$BASE/out" comparison.json --completed-probes
python -m modax_pe.attribution "$BASE/out" stages.json --candidate out
python -m modax_pe.work_counts out counts.json
python -m modax_pe.plot_stages stages.json ABCMB-T4-stages
```
