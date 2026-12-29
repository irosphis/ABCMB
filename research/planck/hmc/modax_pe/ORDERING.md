# Six perturbation kernels on one T4

[Measurements](isolated-t4.json) · [Numeric archive](https://drive.google.com/file/d/1QtqUJbtK3SDwsVqS379qiBAjOPbfxpTu/view) ·
[Compiler isolation](PREBUILD.md) · [Earlier incomplete run](PHYSICAL-T4.md)

## What helped

The main win came from [anchoring the primary solution](ANCHOR.md).
On each attempted step, separate threads work on copies of the primal
equations and different sensitivity columns. Using the same step cap
on every copy repeats much of the time integration before the first
observed source. The primary keeps the usual cap and the other three
copies can take longer error-controlled steps **only** in this prefix.
The primary state is restored at each regime boundary. The method
changes the numerical derivative. Here it is used for proposal forces.

In the six batches, the number of physical attempts for the primary
was 5,142,357. With one direction per device thread, the native pass
made 20,569,428 attempts across all four copies. The anchored pass made
5,142,357 + 3 × 4,137,264 = 17,554,149. In the first phase alone each
follower made 1,485,544 attempts instead of 2,494,394. The measured
saving need not be proportional to this count. Each warp waits for
its slowest active lane. Keeping the two groups of copies contiguous
also matters.

## Matched comparison

The [tested revision](https://github.com/irosphis/ABCMB/tree/628ef8086c1a0b0081e87c84a2f5fc11dac973e4)
uses the physical mixed-precision proposal with 200 modes and 500
requested outputs. Each variant ran on the same six groups of eight
cosmologies, once at each launch rank. The timer below covers only
synchronized perturbation evolution with derivatives. The third column
is one minus the median **paired time ratio** to native. The last
column compares total Planck log likelihood at the same 48 positions
after restoring spectra and nuisance inputs. It excludes priors.

| Variant | Median seconds | Saving | Max absolute log likelihood change |
| --- | ---: | ---: | ---: |
| Native coloured Jacobian and unrolled Rodas5P | 2.10495 | 0% | 0 |
| [Directed sparse order](DIRECTED.md) | 2.08299 | 0.99% | 0.00861 |
| Anchored prefix | 1.74947 | 16.98% | 0 |
| Both changes | 1.72491 | 18.07% | 0.00861 |
| [Reuse stage storage and coefficients](STORAGE.md) | 2.02718 | 3.65% | 0.00318 |
| All three changes | 1.66492 | 20.88% | 0.00870 |

Native divided by all three ranged from 1.2587 to 1.2696 on the
paired batches. The JSON also records incremental ratios against
each arm's immediate comparator. Those denominators differ.

The isolated prefix change preserved **all** sampled spectra, score
components and primary step counters bit for bit. The largest relative
change in the norm of a spectral derivative column was below 0.000069
when measuring the norm of the difference divided by that of the
reference. All three changes together gave 5,734 changed mode counters
and maximum absolute TT, TE and EE bandpower changes of 0.02232,
0.00207 and 0.000514 square microkelvin, respectively. None of the six
variants changed a SimAll score at those positions. A second Cobaya
process checked 384 sets of likelihood inputs with the shared clipy
backend. The largest component error was below 5.46e-12.

Against the independent **numerical path** using full double optics
and physical derivatives, the guided six-parameter force discrepancy
had a 95th percentile of 18.97% for native and 18.26% for all three.
In the fixed 27-dimensional split metric, the 95th percentile norm
of the momentum change from using the mixed path at step 0.58 was
0.03032 or less for native and 0.03122 or less for all three.
The two comparisons use different scales. The mixed evaluation
belongs inside the trajectory. Keep the original FP64 endpoint
and the unmodified SimAll acceptance test.

## End to end and startup

The main native pipeline took 0.43937 s for a batch of eight values
and 2.83908 s with derivatives, compared with 0.11784 and 1.09081 s
in the earlier [conditional DISCO calculation](DISCO.md). Of the
2.83908 s, 2.10500 s went to integration and 0.63220 s to projection.
Removing the measured integration difference alone would predict
about 2.40 s. This is a projection from component measurements.
The six-way experiment did not measure an end-to-end 2.40 s call.

Seven short-lived compiler processes finished. Together they spent
1,776.58 s inside compilation and lookup, or 1,868 s including process
startup and teardown from 16:27:48 to 16:58:56 UTC. They compiled
17 images and loaded four from cache. All three unique intervals
of every measured derivative variant then hit the cache. The largest
child RSS was 2,426,356 KiB. The main process reached 9,691,728 KiB
during setup for the last arm. The sampled board peak was 9,183 MiB
through the main pass and 9,227 MiB for the complete comparison.
The two first native calls after staging took 50.20 and 150.02 s.
The old run died at the fourth variant. This run completed all six.
The previous exit code alone cannot establish why that process died.

To reproduce, follow [the isolated compiler command](PREBUILD.md).
The archive includes the six measured orders, the fixed pilot
metric, version identifiers, launch flags and per-call counters.
For production, test the anchored prefix by itself when preserving
the primal is the priority. Enable the other two changes together
only when the extra gain justifies a numerically different proposal.
