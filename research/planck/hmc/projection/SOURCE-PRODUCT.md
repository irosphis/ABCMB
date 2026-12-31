# Combine the two monopole sources in the wave product

[Implementation](source_product.py) · [CPU replay](source_check.py) ·
[Physical rows](../modax_pe/primary_replay.py) ·
[Pairwise timing and likelihood analysis](../modax_pe/primary_report.py)

The shared grid starts with four fields $A,V,C,P$ at the sparse
perturbation modes. The final three temperature channels use the
monopole combination, a velocity contribution and the polarization
source. The E integral reads the same polarization source. The original
operator expands all four fields at the denser transfer nodes, then
adds the monopole terms. It stores one extra field throughout this
expansion.

For one cosmology, let $W_{ij}$ interpolate at the rescaled transfer
wave number, $K_{jm}$ interpolate from sparse mode $m$ to native
transfer mode $j$, and $k_j$ be the **native** wavenumber there.
Use the same six-point moving stencil as the reference operation.

$$
 M^{(r)}_{im}=\sum_j W_{ij} k_j^r K_{jm}, \qquad r\in\{0,-2,1\}.
$$

Only three maps are distinct. The old monopole has two separately
rounded products. Concatenate along their summation dimension instead.

$$
 S_0=M^{(0)}A + M^{(-2)}V
   = \begin{bmatrix} M^{(0)} & M^{(-2)} \end{bmatrix}
      \begin{bmatrix} A \\ V \end{bmatrix},
 \quad S_1=M^{(1)}C,\quad S_2=M^{(0)}P.
$$

Adding $A$ and $V$ before the maps would be incorrect because their
wave powers differ. The joined product drops one dense output field
and one addition pass, while the number of scalar multiplies stays
the same. Its two matrix launches and different reduction order can
offset the saving. The new code retains all three independently
tabulated radial families, the native low-wave complement, the
FP64 wave quadrature, the lensing potential and full-angle transform.
It changes no source equations. The single-precision arms cast the
maps and fields only after the FP64 geometric calculation.

## Physical host check

[Two physical inputs](source-product-host.json) cover 184 source
modes, 2,496 transfer modes, 499 times and 130 primary multipoles.
The comparison below is limited to the high-wave contribution before
lensing. The error is the largest relative L2 difference over two
cosmologies and TT, TE and EE, versus the original separate product.
The memory column is the CPU executable's XLA temporary estimate.

| Source maps and products | Error | Temporary bytes |
|---|---:|---:|
| Separate FP64 | 0 | 61,403,552 |
| Joined FP64 | 0 | 59,871,456 |
| Separate FP32 | 1.70e−7 | 56,038,304 |
| Joined FP32 | 2.56e−7 | 55,272,672 |

An independent test also differentiates the physical fields and the
moving distance scale with JAX. The tests check T and E separately
when polarization is absent from the temperature source.

## Commands

For the numerical capture use the [wave benchmark](WAVES.md). For
the population and reference inputs follow [the physical comparison](../modax_pe/PRIMARY-REPLAY.md).
This experiment has no effect on the default sampler. It uses the
same SSS history, rescaled radial tables, quintic interpolation and
wide offset Wigner call for four products within each group.
The order is rotated to balance all ordered adjacent pairs.

~~~bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m projection.source_check \
  wave.npz product-host.json
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" regimes replay.npz --channel-products
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.primary_report \
  out "$PAIRED" "$TIGHT" comparison.json --bands-data "$DATA"
~~~

## Same-history T4 replay

[Numeric record](product-t4.json) · [Evaluated code](https://github.com/irosphis/ABCMB/tree/da76bfab38b3d145aedd84dbb14787ac52f18118)

We ran 72 groups of 16 held-out physical rows. Every group used one
SSS evolution and four projections of its history, with balanced order,
the same fifth-degree primary interpolation and the same batched Wigner
transform. The first 12 groups are excluded from warm timings. All
1,152 rows contribute to the accuracy comparison. The control is the
batched endpoint with FP32 radial tables and FP64 high-wave source
products. The production option changes those products separately.

| High-wave products | First projection, s | Warm projection and score, s | Evolution plus projection and score, s | Centered RMS difference in log likelihood from control | From tight CLASS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate FP64 | 28.33 | 0.39489 | 0.72116 | 0 | 0.090929 |
| Joined FP64 | 38.69 | 0.39869 | 0.72497 | 0.00000933 | 0.090929 |
| Separate FP32 | 32.41 | 0.36341 | 0.68968 | 0.00003249 | 0.090935 |
| Joined FP32 | 28.97 | 0.36623 | 0.69250 | 0.00006386 | 0.090938 |

The joined FP64 contraction won 19 of 60 pairs. Reducing the number
of live fields did not reduce the mean latency. The separate FP32
products finished faster than the control for all 60 pairs, saving
31.47 ms per group. The median paired speed ratio was 1.086 and
its 10th and 90th percentiles were 1.054 and 1.122. The common
evolution time was 0.32627 s. With that cost added once per method,
the saving is 4.36%. The first projection includes compilation and
depends on cache state. Peak board use for the combined replay was
8,955 MiB, and the four-arm worker ran for 799.37 s.

The CPU producer took a median 0.829 s per warm group. It can overlap
four projections in this replay. A sampler would need one projection
per history, so host latency can hide the device saving. This run
contains no new chain transitions. It makes no new DISCO measurement.

For separate FP32 versus the control the maximum absolute log likelihood
change was 0.000107 or less. The maximum absolute changes in $D_\ell$
were 0.001821, 0.00004215 and 0.00000790 squared microkelvin for TT,
TE and EE respectively. The change in the six reweighted means stayed
below 0.00000468 reference SD. This estimates sensitivity on the
existing population. None of the three product variants changed a
SimAll value from the control. The tight CLASS spectrum changed that
term on 1,012 of 1,152 rows. Its separate solver and physics settings
are described in the [comparison protocol](../modax_pe/PRIMARY-REPLAY.md).
A CPU Cobaya wrapper checked all 4,608 saved projection scores with
a maximum component error below $6.83\times10^{-12}$.

### Using the measured operator

Add `--fp32-source-products` to a shared-grid sampler with
`--single-tables`. The initial calculation of interpolation weights
and the native low-wave complement keep their existing precision.
The moving-grid fallback retains its original operator. Check
`common_grid.source_products` for `separate32`. This is independent
of the ODE regime precision, radial table storage, primary interpolation
and thermal integration. The default source products remain unchanged.

### Raw replay for the owner

[Part 1 of 4](https://drive.google.com/file/d/1tTmXegxV3LJeDnnFsyeSZFA5wXf6uiOf/view) ·
[Part 2 of 4](https://drive.google.com/file/d/1_O5-rX1Ns8QWnEsRuN9jNzCxbHyy7uFM/view) ·
[Part 3 of 4](https://drive.google.com/file/d/1OWfD8T64sZUInZamOBwM9Z2Lr3Xwfek9/view) ·
[Part 4 of 4](https://drive.google.com/file/d/1jKRa8bloIljNEmHVONhFG_3icxYqnIGX/view)

A separate [time projection](TIME-PANELS.md) changes the order of the
optical contraction before the four separate FP32 products. It has
its own error budget and opt-in switch.
