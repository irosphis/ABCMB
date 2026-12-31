# Can a device batch replace overlapped host histories?

[Device stage](thermal_device.py) · [Measurement](thermal_device_replay.py) ·
[CPU replay](thermal-device-host.json) · [Linear solver](THERMAL-LU.md) ·
[Parallel output and two worker batches](THERMAL-SAVES.md)

## Execution order

For a given cosmology the 200 perturbation modes share one expansion
and thermal history. This leaves just 16 independent recombination
trajectories per 16-row group. In the existing worker an ordered host
service processes one group at a time using two threads over eight
pairs. A group returns 57 leaves in two buffers (25,928,064 bytes).
Most of this preparation overlaps another group's perturbations,
projection and score.

The alternative maps each adaptive HyRex phase over all 16 inputs using
the pinned ABCMB vectorized solver. The phase runs until the last
active element finishes. Preserve the local time grids, adaptive
controllers, optical-depth inversion, expansion clock, Saha panels,
opacity cells and pivoted chord solves. Restore the pair layout
by reshaping leaves. The device program takes six cosmological inputs
and returns the background tree without the host service. A common
encoder forms the perturbation inputs on the selected device. This
experiment ends at that boundary.

Let $H$ be the time to produce one thermal group on the CPU, $G$
the device time for the rest and $W$ the new resident thermal cost.
Ignoring startup and drains, an ideal two-resource pipeline takes
$\max(H,G)$ per group. Consecutive resident stages take $W+G$ if
they use the device serially. The resident design then has to save
more in waiting, packing and transport than it adds to the device
schedule. Compiling both into the same graph may change both costs.
Only a full sampler can measure a net improvement.

## Reproduction

Use the [held-out 32-chain positions](PRIMARY-REPLAY.md) and the
[locked packages](cu13.txt). Set the Python paths as in [RUN.md](RUN.md).

~~~bash
export JAX_PLATFORMS=cuda,cpu MODAX_TARGET=cuda JAX_ENABLE_X64=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m modax_pe.thermal_device_replay positions.npz thermal-t4.json --groups 12
~~~

Use CPU for both platform variables for the host check. The first
group supplies cold timings. Twelve preselected 16-row groups use
alternating order, with blocking synchronization per stage. The
pair arm includes conversion of parameters, CPU execution and packing,
transfer and reconstruction. These times are serial and exclude
overlap. The comparison checks expansion and scattering fields, initial
conditions, start and save times, the coefficient tables and every RSA
cut, including the first group. It includes no Boltzmann solve or score.

In the CPU check on an AMD EPYC 9V74, the median durations through
encoding were 0.330 s for pairs on two threads and 0.627 s for the
mapped batch. Pairs won all 12 warm groups. The 41,600 RSA switches
matched exactly. Maximum coefficient-table discrepancy divided by one
plus the absolute reference value was below 1.2e-11. These numbers
measure two schedules on the CPU only.

## Colab experiment on the T4

[Measured iterations](thermal-t4.json) · [Two-worker comparison](workers-colab.json) ·
[Revision](https://github.com/irosphis/ABCMB/tree/6e609309bb7c6235b6b56f21b10bcb88479e7a72) ·
[Timing reduction](device_stages.py)

This used a Tesla T4 and a two-core Intel Xeon at 2.00 GHz in the
same Colab allocation. The isolated CPU measurement and the three-way
comparison used separate processes with the same input groups.
In each of 12 warm groups we timed all three paths in a balanced
order. The timer ends with the coefficients, starts, streaming events,
initial states and save times ready on the GPU.

| Method for 16 rows | Median complete ms | Faster than CPU pairs |
| --- | ---: | ---: |
| Two CPU threads over eight pairs, then copy and encode | 437.35 | — |
| One 16-row GPU map, original interpolation | 1241.83 | 0 / 12 |
| One 16-row GPU map, parallel interpolation | 774.05 | 0 / 12 |

The ordinary and parallel device programs had 25 and 21 compiled
while operations. Their first thermal evaluations cost 100.06 and
90.35 s. The first device encoder cost another 4.81 s for the
ordinary program and was reusable by the parallel program.
Compilation included different previously executed stages. XLA
temporary estimates were 7,865,696 and 18,053,728 bytes respectively.
Peak sampled board usage was 1,169 MiB over this thermal experiment.
The GPU programs used the default physical backend on the device
and returned device arrays. Compiled text contains Python custom
call lines in both cases. These counts describe the executable,
not the number of host calls taken during a successful evaluation.

The CPU service alone took 410.42 ms at the median. Sending the row
parameters to the CPU took 0.33 ms, copying back and unpacking took
8.56 ms, and encoding took 17.71 ms. These are marginal medians.
Their sum can differ from the median complete time. The device
calculation saved little transport and added considerable serial
work. Its faster interpolation schedule reduced the median of
paired times by a factor of 1.60 relative to the ordinary map,
but still took 1.77 times the CPU-pair time by the ratio of full
medians. CPU preparation can also overlap GPU processing of another
group in the sampler.

All 41,600 mode boundaries, including the first group, retained the
same radiation streaming cut and activation. The largest scaled
coefficient error was below 1.69e-11 against CPU pairs for both
device methods. These conclusions apply to this model, precision,
width and hardware. In particular, they say nothing about a wide
population using a different recombination method.

The [second host schedule](THERMAL-SAVES.md#two-cores-on-the-colab-host)
reduced CPU time further. Its timer stops at packing. The table above
uses the original pair producer for the full transfer comparison.
For reproduction add `--compare-saves` to the device command and use
a separate CPU process for the worker comparison.
