# Two optional projection profiles for ABCMB

[Sampler command](../modax_pe/RUN.md#compact-projection-profiles) · [T4 timing and accuracy](../modax_pe/optics-t4.json) · [CPU sensitivity check](compact-host.json) · [Control run](../modax_pe/PLANCK-CHAINS.md)

The `disco` option keeps ABCMB's equations, time-dependent sources, recombination
history, reionization model and units. It borrows angular and line-of-sight
resolution choices from [DISCO-CMB 1.1.0](https://github.com/cosmo-sims/DISCO-CMB/tree/v1.1.0).
There is no DISCO solver or trained model in the ABCMB sampling path.
Both options change the numerical target. The original endpoint remains the
default. Lensing of TT, TE and EE is included. Reconstruction is off.

## What the option selects

| Operation | Previous time224 control | `compact` | `disco` |
|---|---|---|---|
| Perturbation histories per physical sky | 200 modes, 500 saves | same | same |
| Transfer wave numbers, primary knots | 2,496 and 130 | same | same |
| High-wave time columns | 224 | 224 | 120 with late cut |
| Low-wave integral | native correction | shared grid only | shared grid only |
| Primary spectrum | quintic in raw Cl | same | same |
| Lensing potential | dense Limber | 38 local queries per time | same as compact |
| Wigner transform | 3,761 multipoles at 3,833 angles | 3,399 at 276 | same as compact |
| Observed multipoles | 2 through 2,508 | same | same |

These are the research branch's flat LCDM settings. All three rows of
temperature, polarization and cross power use the same spectra with
different integral kernels. The JAX endpoint produces lensed TT, EE,
BB and TE as raw $C_\ell$ in $\mu\mathrm{K}^2$, with zeros at 0 and 1.
Conversion to $D_\ell$ is reserved for diagnostics where required.
The physical endpoint reads a distinct history for each row.
A distance ratio outside 0.94 to 1.06 selects the native moving
projection for that row. Both branches have the same shape.

## Why it takes less time

**Lensing.** A full correlation transform spends work reconstructing the
unlensed signal. [The compact transform](compact_lens.py) carries the
original spectrum in FP64 and integrates only its change,

$$
\widetilde C_\ell=C_\ell+
 2\pi\sum_i w_i d^\ell(\beta_i)
 [\widetilde\xi(\beta_i)-\xi(\beta_i)] .
$$

The implementation combines the two spin channels for E and B. It
uses ABCMB's existing shear terms and the stable exponential difference
in [angular.py](angular.py). It retains the nodes of a 4,424-point
Gauss-Legendre rule at $\beta\le\pi/16$ with a cosine-squared taper
over the last fifth. Wigner elements and $1-d^\ell_{11}$ are generated
in FP64 before storage in FP32. The final addition and likelihood
are FP64. The change in precision is local. Keep JAX x64 enabled.

**Deflection.** Sample the potential on the unique integer multipoles
of 40 geometrically spaced points between 2 and 3,400. Interpolate
$[L(L+1)]^2 C_L^{\phi\phi}$ as a natural cubic in $\log L$. Instead
of first interpolating the matter history onto 2,000 fine waves,
[the local evaluation](compact_projector.py) queries
$\delta_m/k^2$ at $k=(L+1/2)/\chi$ using four neighboring log-wave
nodes. It keeps the high-wave log continuation and all lens integration
times. ABCMB's linear Limber model is retained even at small $L$.
DISCO-CMB has a different low-$L$ prescription. Adopting its sampling
density does not make the two physical predictions identical.

**Radial work.** The second profile applies the
[DISCO support criterion](https://github.com/cosmo-sims/DISCO-CMB/blob/v1.1.0/src/discocmb/grids/_operators.py)
on the fixed reference grid,

$$
 k\chi_{\max}\ge\ell-4\sqrt[3]{\ell},\qquad
 k\chi_*\le\ell+2500 .
$$

Each tile stores only the enclosing column range, with the exact
mask inside it. At $z<40$ the late source weight tapers in $\log k$
between 0.02 and 0.04 inverse Mpc. This cutoff applies to primary
projection only. The first 384 waves use 499 time columns. The other
2,112 retain 80 individual columns and five groups of eight discrete
polynomial moments from the region ending at index 245. The
[banded contraction](ray_bands.py) reduces radial storage from
977,873,664 to 355,928,832 bytes. The GPU also holds fallback tables,
the evolution state and other arrays. A table size is not a peak VRAM
measurement.

## Same-position timing and accuracy

The [paired design](../modax_pe/PRIMARY-REPLAY.md) uses 36 rounds of
32 physical positions, split into 72 groups of 16. All groups enter
the accuracy calculations. The mean device costs use the final 60
groups after synchronization. Separate T4 allocations share the same
inputs. The repeated local projection shows the difference in timing
between allocations. The final column subtracts the mean of
$\log\mathcal L_{\rm trial}-\log\mathcal L_{\rm tight\ CLASS}$
before computing its RMS.

| Allocation | Operation | ODE ms | Projection + score ms | Sum ms | Centered RMS |
|---|---|---:|---:|---:|---:|
| A | time224 control | 328.4 | 318.0 | 646.4 | 0.091 |
| A | angular window and compact transform | 328.4 | 196.5 | 524.9 | 0.108 |
| A | add sparse potential | 328.4 | 184.2 | 512.6 | 0.108 |
| A | add local matter queries | 328.4 | 165.6 | 493.9 | 0.108 |
| B | local repeat | 317.3 | 157.3 | 474.6 | 0.108 |
| B | drop native low-wave correction, compact | 317.3 | 99.5 | 416.8 | 0.107 |
| B | band and keep native correction | 317.3 | 149.8 | 467.1 | 0.051 |
| B | band and drop native correction, disco | 317.3 | 91.5 | 408.9 | 0.051 |
| Reference | DISCO-CMB 1.1.0 and DISCO-EB 2.7.0 | 110.6 | 46.9 | 157.5 | 0.888 |

Within each allocation all four projections read the same perturbations.
The DISCO reference takes the ABCMB reionization midpoint as an input.
Its mode count (164), saves (600), multipole knots (125) and transfer
waves (2,664) differ. These device times omit thermal preprocessing,
compilation and MCMC. Ratios between allocations are indicative.
The two principal savings are the restricted angular correction and
eliminating a separate low-wave evaluation. The band gives a smaller
runtime gain and removes a substantial table allocation.

Comparing time224 to local gives a centered RMS difference of 0.02572,
a maximum absolute change of 0.08290 and 17 changes in raw SimAll
scores. Comparing compact to disco gives 0.06616, 0.25264 and zero
changes respectively. The latter cut happens to oppose an existing
residual against CLASS over this sample. Its better RMS here cannot
establish higher accuracy throughout parameter space. Keep the mean
offsets, absolute TE residuals and reweighting uncertainties in the
[machine-readable results](../modax_pe/optics-t4.json) when comparing
approximations. Independent CPU Cobaya rescoring of the same 4,608
spectra per allocation agrees to within $6.2\times10^{-12}$ in
each component. Both paths use clipy.

## Local derivatives and limits

The [host check](compact_host.py) starts from two saved physical skies
and six unlensed tangent columns. It perturbs the spectra along each
column, and varies the 21 nuisance parameters directly. It includes
Plik, Commander and the priors in the smooth score. SimAll stays in
the endpoint value only. For central differences of 0.1, 0.03 and
0.01 proposal scales, the larger relative cosmology norm mismatch
between AD and differences was 0.00024, 0.00139 and 0.00331 for the
FP32 table. Subtraction at tiny steps is sensitive to rounding.
The FP64 versions give 0.000025, 0.0000047 and 0.00000052. The
nuisance check reaches $2.7\times10^{-7}$ at the smallest step.

Changing the angular approximation moves the smooth force by 2.48%
and 5.86% relative to the original transform. FP64 gives almost the
same shifts. These tests isolate lensing and likelihood derivatives.
They do not differentiate the adaptive evolution, the radial band
construction or the local matter queries. The sampler below uses a
fixed proposal response. A new live-gradient path would need its own
checks through all those stages.
