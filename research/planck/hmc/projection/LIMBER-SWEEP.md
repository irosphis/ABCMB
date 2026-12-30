# Fusing the linear lensing potential and its angular derivatives

[Original two-moment calculation](LIMBER.md) · [CUDA loop](limber_sweep.cu) ·
[JAX boundary](limber_sweep.py) · [Moving sky](moving_angles.py) ·
[Tests](test_limber_sweep.py) · [Physical replay](sweep_bench.py)

The [time preparation](factored_limber.py) uses the original 500 moving
times, transfer histories and trapezoidal weights, including the observer
mask. All 3,761 multipoles and 2,000 fine spline knots are retained.
The dense-output interpolation and the compact slope operator remain in
JAX. The new boundary is between the spline coefficients and the two
reduced angular moments.

## Which work is redundant?

The CMB density and its logarithmic high-wave extension describe disjoint
intervals. In the vectorized JAX control, selection between the two
branches occurs after expressing both lookups. In the archived pair
the high-wave extension is needed for roughly 12% of the angular cells.
The CUDA loop chooses the applicable branch before performing the lookup.
It sweeps consecutive times at fixed multipole, reusing the previous
logarithmic interval as a cursor. The backward correction also permits a
decreasing query. No lookup table depends on a pilot cosmology.

Write $q=\log(\ell+\frac12)-d$, $d=\log\chi$, and let $F$ be the
interpolated density divided by $k^2$. In an interior cell with cubic
Hermite operator $H$ on fixed knots,

$$
 \mathrm d_j F=H[\mathrm d_j v,\mathrm d_j v'](q)
             -\partial_q H[v,v'](q)\,\mathrm d_j d .
$$

On the extension let $u$ be the linear interpolant of
$\log|\delta|$ against log wave number. Then

$$
 F=\exp(u(q)-2q),\qquad
 \mathrm d_j F=F\{\mathrm d_j u|_q+(2-u')\,\mathrm d_j d\}.
$$

The linear interpolant uses constant continuation outside its last
knot. The low-wave expression also preserves the factor
$(k_{\mathrm{clipped}}/k)^2$ and the symmetric derivative of clipping
at the boundaries. The physical wave numbers must be fixed. A moving
wave grid produces an invalid result and must use the general JAX path.

A thread processes 16 times and accumulates $\sum wF^2$, its dynamical
derivatives and $\sum d\,wF^2$. The last moment supplies the tilt column
using the actual wave number, including beyond the last density node.
The remaining contraction, normalization and two primordial chain rules
use JAX. This is an explicit first-order operator. It shares each cell
index and interpolation coordinate across physical directions.

## CPU and compiler checks

With the CUDA loop compiled as C++17 and evaluated through the JIT
graph, the largest relative L2 differences from the compact JAX
calculation were $1.21\,10^{-15}$ for the primal and $4.65\,10^{-16}$
for the physical derivatives. The input contains two real cosmologies
and six parameter directions. Separate tests exercise both
extrapolations, exact endpoints, reversed time order, one, two and
five input columns, and a complete projection from synthetic transfer
histories through TT, EE, BB and TE. The SM75 compiler reported 64
registers for the value and 74 for the joint kernel with no spills.

There is a cost to preparing all time slices before the sweep. The CPU
compiled temporary estimate for a joint pair rose from 70,911,048 to
321,102,056 bytes. GPU temporary estimates, measured board high water
marks and complete projection latencies must be considered separately.

## Reproduction

Use the [physical input and package versions](LIMBER.md). Its SHA256
is 9e757c346bfc856508dcedb90457bfb206c92605a6e0356480fa3ac5f1514529.
Use an empty directory per result, with HMC and the repository on
the import path.

```bash
export JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
JAX_PLATFORMS=cpu python -m projection.sweep_bench limber.npz host --host --count 0
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m projection.sweep_bench limber.npz out/sweep --count 16
```

The `angles` [end-to-end optical comparison](ANGULAR-BLOCKS.md) adds
two arms. The `sweep` arm combines the new potential with the standard
full-angle kernel and two local responses. The `combined` arm uses the
same potential and joint CUDA angular columns. Both share the
`ordered` radial evaluation. The physical drivers accept
`--endpoint-sky ordered-sweep` and `--endpoint-sky ordered-combined`.
These flags leave the split proposal force and acceptance rule unchanged.

## Live physical forces

The [shared radial projector](shared_sky.py) also accepts the time sweep.
It still computes the original coarse fields, moving source interpolation,
two radial families, in-tile power integral and angular response. Only
the call that supplies the potential and its six physical columns changes.
The four evolving directions share five device rows with the primal.
The final two directions are reconstructed from the normalization and
log moment. There is no potential derivative through the time sweep
beyond these explicit first-order responses.

Use `--sweep-limber` with a live four-direction [physical preset](../modax_pe/physical_run.py).
The preset always uses the bounded, compact moment calculation. This
switch leaves the FP64 endpoint and the raw SimAll test independent.
The separate `--endpoint-sky` argument chooses the endpoint implementation.

A host compilation of the CUDA loop ran inside the complete shared
physical force on two saved ABCMB histories. This used CPU integration
for the long-wave correction and the same mixed-precision products for
the 192-wave tiles. The saved TT, EE, BB, TE values, their six columns,
component scores and smooth forces all agreed bit for bit with the
blocked implementation on these two rows. The separate CPU replay
agreed within 4.33e-12 on the four sets of component scores. This
checks the host path. It does not measure device timing.

## Device measurement on the T4

[Timing arrays and comparison errors](angles-t4.json) ·
[Angular replay](ANGULAR-BLOCKS.md)

Sixteen synchronized warm calls in alternating order used two fixed
physical matter histories and the same angular and time nodes. The
potential step includes spline preparation, the integrals and assembly
of the requested outputs. Joint evaluation carries four dynamical
directions and the two primordial responses.

| Milliseconds per pair | Panel control | Time sweep | Median paired ratio |
| --- | ---: | ---: | ---: |
| Potential | 16.345 | 5.119 | 3.20 |
| Potential and derivatives | 45.970 | 15.785 | 2.91 |

The largest relative norm difference was $1.99\times10^{-16}$ on
values and $5.02\times10^{-15}$ on derivative columns. The device
launch only covers part of the physical model. At this batch size
there are about 11 ms per value pair or 30 ms per joint pair to
recover if the isolated savings carry over to the full projection.
[The moving comparison](PANELS.md) recomputes this effect within
a complete projection.
