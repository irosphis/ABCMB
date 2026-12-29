# Accumulate angular spectra inside wave tiles

[Contraction](wave_sum.py) · [Projection](shared_sky.py) ·
[Nonuniform-grid and tangent tests](test_wave_sum.py) · [CPU replay](wave-sum-host.json)

## What changes

The bounded projector forms T and E for 192 transfer waves at once.
Concatenating every tile and then differentiating the full trapezoid
keeps a large five-column array live. Expanding this to six physical
directions also allocates zero transfer columns for the two primordial
seeds. The optional reduction finishes the spectral integral before
leaving the tile. It stores TT, TE and EE at the selected multipoles
and then sums the partial spectra.

For physical waves $q_i$, let $h_i=q_{i+1}-q_i$, with fictitious
outside differences equal to zero. The full-grid coefficients are

$$
 w_i=\frac{h_{i-1}+h_i}{2}\,
     \frac{4\pi A_s}{q_i}\left(\frac{q_i}{k_*}\right)^{n_s-1} W(q_i).
$$

Compute them **before** partitioning the waves. A trapezoid on each
tile separately would drop the intervals crossing tile boundaries.
For $X,Y\in\{T,E\}$ sum $w_i X_i Y_i$ over the tile. The tangent is

$$
 \delta C_\ell^{XY}=\sum_i\big[\delta w_i X_i Y_i+
               w_i(\delta X_i Y_i+ X_i\delta Y_i)\big].
$$

The first term has six columns including the tilt, amplitude, moving
wave grid, widths and moving window. The state term needs just the
four dynamical columns. Both terms include the correct TE cross
products. A separate native long-wave integral uses the complementary
window on its own grid. Its contribution and all angular lensing
operations remain in FP64. The projection uses the same basis,
support and time nodes and keeps the full strength of lowE at the
acceptance test.

## Measurements

On the [two-row input](https://drive.google.com/file/d/1B6C1zDoGENhBdnwnLua2qrmrhc3dQw3L/view)
the complete CPU projection includes the native long waves, Limber
moments, angular response and Planck score. Comparing the same wave
product precision before and after the reduction gives the following
largest absolute or relative differences.

| Wave products | Component log score, abs | Six-column spectral derivative, relative L2 | Scaled physical force, relative L2 |
| --- | ---: | ---: | ---: |
| FP64 | 4.55e-13 | 6.22e-16 | 2.18e-13 |
| FP32 | 2.28e-13 | 4.61e-16 | 2.87e-13 |

The standalone rescaled integral on the CPU reports 239,253,280
temporary bytes in the full-grid controls. Reducing per tile uses
167,961,128 bytes with FP64 wave products and 135,769,640 with FP32,
according to XLA. Device peaks and sampling throughput require a
separate run. The default remains the full-grid reduction.

## Replay

Use the [wave environment](WAVES.md), the same numeric input
`wave.npz` and the [corresponding seeds](wave-seeds.json). Both
timed arms omit the common native long-wave calculation. The four
variants alternate launch order. All measured calls synchronize.

```bash
python -m projection.wave_bench wave.npz wave-reduce \
  --power "$HMC/projection/wave-seeds.json" --count 12
```

Pass `--reduce-waves` together with `--bounded-sky` to the forward
pipeline or the shared projection of the split HMC sampler. This
flag leaves the independent FP64 endpoint solver untouched.
