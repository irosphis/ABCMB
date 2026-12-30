# Exact polarization support in the moving line of sight

[Source mask](radial.py) · [Kernel](radial.cu) · [CPU checks](test_inverse_radial.py) ·
[Physical transfer hashes](spin-host.json)

For a fixed cosmology and transfer wave, the temperature and E-mode
updates at a time cell can be written

$$
 T \mathrel{+}= q_0\phi_0+q_1\phi_1+q_2\phi_2,\qquad
 E \mathrel{+}= q_E\phi_E .
$$

The four source channels include their quadrature weights. When the
photon quadrupole is absent from a late interval, the last two
channels may be identically zero on the refined wave grid.
Test the actual inputs after interpolation. For each row and wave
compute one integer

$$
 s=1+\max\{ i:\exists d\;\; q^{(d)}_{2,i}\ne0
          \ \lor\ q^{(d)}_{E,i}\ne0\}.
$$

Use $s=0$ for the empty set. The column index $d$ includes the
primal and all supplied tangents. A primal test alone can discard
a nonzero derivative. There is no amplitude threshold. Holes, late
reactivation and nonfinite entries cannot shorten the active prefix.

On the [ordered path](RECIPROCALS.md), split only the oscillatory
polynomial phase at $s$. The suffix still evaluates both adjacent
orders for the monopole and dipole. In the derivative path it must
also evaluate

$$
 \delta T =
  \delta q_0\phi_0+\delta q_1\phi_1+
  k\delta\chi\left(q_0\phi_1 + q_1(2\phi_2-\phi_0)/3\right).
$$

In particular the radial quadrupole remains in the dipole's
argument derivative. The tabulated transition region and the analytic
high-argument branch keep their original loops. Accumulation order,
wave grid, time grid, Wigner tables and lensing data are unchanged.

## Physical host replay

Two physical histories supply 4,992 wave trajectories with 499 cells
each and 130 multipoles. The last active lengths are 153, 435 and 499
for 2,422, 2,104 and 466 trajectories. These counts agree with all four
dynamical tangent columns enabled. Among 204,971,327 oscillatory cells,
90,662,638 skip the two source channels. Of these, 89,208,462 lie in
groups of 32 neighboring waves whose entire time slice has zero
polarization input. The active Bessel phase can still differ by lane.

A C++ replay of the CUDA sources gives identical SHA-256 digests for
all 1,297,920 primal transfers and for the full 6,489,600-entry
primal and tangent array. This checks the radial operator before
power integration. NVRTC targeting SM75 reports 74 registers per
thread for the forward kernel and 126 for five columns, identical
to the ordered control, with no spills. These work counts and
compilations alone leave device throughput undetermined.

## Reproduce the source counts

Use the FP64 pair linked from [the panel study](PANELS.md).
The host tests use additional synthetic patterns with a nonzero
late derivative even if the corresponding value is zero.

~~~python
import numpy as np
from projection.radial import polarization_stops

with np.load("ABCMB-radial-input.npz", allow_pickle=False) as data:
    q, chi, k, spec = (data[key] for key in ("fields", "chi", "k", "spec"))
stop = np.asarray(polarization_stops(q[None]))
x = chi[:, :, None] * k
high = np.sort(spec[:, (3, 5, 7)].max(axis=1))
cells = np.searchsorted(high, x, side="right") * (x < 8192)
inactive = np.arange(chi.shape[1])[None, :, None] >= stop[:, None]
print(np.unique(stop, return_counts=True))
print(cells.sum(), cells[inactive].sum())
~~~

Use `--endpoint-sky spin` to request this FP64 endpoint in the physical
driver. The complete moving comparison times it against the ordered
control using the same coefficient buffer on every call.

## T4 result

[Measurements](blocks-t4.json) · [All variants](PANELS.md)

The support test saved 9.66% of the stand-alone ordered radial interval
(173.34 to 156.59 ms per pair). For the whole moving projection the
median fell from 1.07948 to 1.01950 s per eight rows for values, and
from 4.93207 to 4.75813 s including six spectral derivatives. The 44.2%
cell count is a measure of the polarization work that can be skipped.
Temperature, shared recurrence terms and lensing still have to run.
The measured combined optical layout used ordered coefficients without
the spin optimization.
