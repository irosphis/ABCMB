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
