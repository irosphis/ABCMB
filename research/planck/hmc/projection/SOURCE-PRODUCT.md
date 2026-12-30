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
