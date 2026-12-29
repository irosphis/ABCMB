# Sharing the radial projection across trajectories

[Architecture](ARCHITECTURE.md) · [Packed projection](../projection/shared_sky.py) ·
[Physical partition](../projection/long_waves.py) · [CPU results](../projection/shared-host.json) ·
[Driver](run_pipeline.py) · [Precision inside the wave product](../projection/WAVES.md)

This research path changes the optical quadrature and the way the
pipeline schedules work. It retains all 200 perturbation modes and
the 500 physical output times, and uses real thermal and perturbation
solutions for each cosmology. It is a candidate for proposal forces.
The reference endpoint is still the moving-grid ABCMB evaluation.

## Build one radial operator

Let $\chi$ be distance from the observer. Fix one reference entirely
before sampling. For each input set $s=\chi_0/\bar\chi_0$ using the first
source distance. Change variables to $q=\bar k/s$ and $\chi=s\bar\chi$.
The oscillatory argument $q\chi=\bar k\bar\chi$ and the logarithmic wave
measure are invariant. Distances and time weights are recorded for the
physical reference input. The table contains only radial functions.
Changing a trajectory changes its $s$, its source history, the shifted
wave and time stencils, the lensing potential and the primordial spectrum.

This uses the same stretch principle as the [earlier cached path](../projection/README.md)
and [DISCO-CMB](https://github.com/cosmo-sims/DISCO-CMB). Our scaling uses
the early edge rather than a fixed last-scattering index. The code
keeps ABCMB's sparse KSet matrix, four source channels, native radial
functions and its own lensing prescription.

### Contract coarse fields first

Write $U$ for the four coarse arrays in the
[source factorization](../projection/CHANNELS.md), $S$ for the time
resampler including $s\bar w$, and $P(s)$ for interpolation from the
fine wave grid to $q$. The unchanged operator on a given coarse field is

$$
   F_c(s)=P(s)\operatorname{diag}(g_c)M U_c S^\mathsf{T},\qquad
   g_c\in\{1,k^{-2},k,1\}.
$$

Time and wave interpolation act on independent axes. Apply the time
stencil on 184 modes first, and compose the wave interpolation and the
original KSet panels before contracting all times. The resulting map
$W_c=P(s)\operatorname{diag}(g_c)M$ has just one independent input,
the distance ratio. With $V_c=U_c S^\mathsf{T}$,

$$
   \partial_i F_c=W_c\partial_i V_c+(\partial_s W_c)V_c\partial_i s.
$$

One scalar JVP per row evaluates the second map. The matrix product
uses the value and all physical directions as columns. A tile groups
192 reference wavenumbers. It keeps every source knot the moving
stencil could touch throughout $|s-1|\le0.06$. It also omits only
multipoles below whose tabulated radial cutoffs every argument in
that tile lies. The layout is static. Outside that distance range
or with a nonmonotone distance grid the fast path returns nonfinite
values and the driver fails. No such point is redefined as zero prior.

### Use three tables

Form the temperature integral with one multiplication of the flattened
three radial families against their source vectors. Reuse the first
family for the E-mode integral,

$$
 T_{\ell E}=\sqrt{3(\ell+2)(\ell+1)\ell(\ell-1)/8}
 \sum_j j_\ell(x_j)\sqrt{6} P_j/x_j^2,\qquad x_j=\bar k\bar\chi_j .
$$

This removes the fourth stored family and uses the same Bessel reads
for multiple rows and sensitivity columns. The host example has
1,558,987,776 radial bytes versus 2,590,648,320 in the original full
four-table layout. The new number depends on the reference distance.
The cached values and the radial products use FP32. Interpolation
weights, spectra and sensitivities at the interface use FP64.
The lensing correction uses the [angular method](../projection/OPTICS.md)
at fraction 1/8. Peak GPU use also includes histories, derivatives,
compiler temporaries and the allocator.

## Treat large angles separately

A finite resampling rule has errors even at a fiducial where its
values agree. In the two host inputs the largest absolute error
in a spectral derivative occurred for the baryon derivative of
temperature at $\ell=2$. Changing the six-point stencil to seven points
did little. Instead split the *integral* with a smooth function
$w(k)$ of the physical wavenumber. For $a$ the 128th transfer wave
let $t=\operatorname{clip}(2k/a-1,0,1)$ and
$w(k)=t^3(10-15t+6t^2)$. For a power integrand $F$,

$$
 C_\ell = \int (1-w(k))F_{\ell,\rm native}(k)\,d\ln k
       + \int w(\bar k/s) F_{\ell,\rm shared}(\bar k/s)\,d\ln\bar k .
$$

The short native integral uses all original source times. Its last
weight is exactly zero. The second weight moves with $s$ and carries
its derivative. Neither contribution applies a cutoff to the physical
perturbation solve or the lensing potential. Different quadratures and
finite bounds in the second term still affect the result.

The [host test](../projection/shared-host.json) used two physical
trajectories and their derivatives. Entries are maxima over the inputs
and directions. Relative spectral derivative errors use the Euclidean
norm over channels and multipoles within one direction. The smooth
force error uses six scaled physical coordinates. All numbers refer
to the moving FP64 projection. None of these checks changed the two
original SimAll scores.

| Method | Max relative derivative of C | Max relative derivative of D | Max relative derivative of D below 30 | Max absolute log likelihood change | Max relative smooth force |
|---|---:|---:|---:|---:|---:|
| Six points | 0.0082513 | 0.0002905 | 0.011909 | 0.000344 | 0.000458 |
| Seven points | 0.0083062 | 0.0002832 | 0.011987 | 0.000375 | 0.000586 |
| Six points plus native long waves | 0.0000337 | 0.0002734 | 0.000267 | 0.000492 | 0.000468 |

The change strongly improves the large-angle derivative. It does
little for the high-multipole derivative and slightly worsens the
maximum likelihood and force residuals at these inputs. The CPU
version calls the native JAX radial functions for long waves. Its
GPU counterpart uses the existing [CUDA implementation](../projection/radial.cu).

## Save active times, overlap independent batches

Each mode passes through up to four phases. The previous implementation
placed the entire output grid in every phase, clipping all out-of-phase
times to the two boundaries, then masking the three unused copies.
The [window packer](windows.py) determines contiguous save ranges for
groups of wave numbers. A pilot sets the static capacity. Each physical
batch checks every range. An overflow sends that phase through the
original full grid via a device conditional. The modax integrator still
sees both true endpoints and all requested times of that phase. Samples
on interior events belong to the phase on the right. The origin belongs
to the last live phase. The reassembled fields then receive the original
moving-time corrections. This needs no new modifications to modax.

The [FP64 host comparison](window-host.json) covers two cosmologies,
200 physical modes per row, all 500 requested times, 25 fields and the
primal plus four tangent columns. The 200,000 active samples fell into
groups of 84,203, 1,021, 63,331 and 51,445. The two wave groups reserved
359,200 of the previous 800,000 observation slots in total, excluding
the two mandatory endpoints per phase and mode on both paths. All
25 million values, per-mode status words and step counters agreed
exactly. Both runs took 208,013 attempted steps including 7,316
rejections. XLA estimated 967,709,376 temporary bytes, down from
1,022,952,264 on this host. Neither the slot count nor this estimate
measures GPU savings. The large first-call time includes host code
generation and is not a warm throughput measurement.

The [execution layer](pipeline.py) overlaps one CPU HyRex calculation
with a GPU calculation on another independent batch. The CPU passes
two buffers per batch. The producer never sees the next state of the
same Markov chain in advance. Samples include startup and drain for
both the serial and overlapped sequences after a separate first call.
Serial and overlapping results must match exactly for spectra,
Jacobian, scores, smooth gradients and counters. The final analysis
compares with the [matched baseline](DISCO.md), including paired
likelihood residuals and the actual number of slow-path invocations.

## Eliminating a radial family

The [two-family operator](../projection/two_radials.py) uses the
spherical Bessel equation at $x=\bar k\bar\chi>0$,

$$
 j_\ell''+\frac{2}{x}j_\ell'+\Big(1-\frac{L}{x^2}\Big)j_\ell=0,
 \qquad L=\ell(\ell+1).
$$

ABCMB's third temperature kernel satisfies
$\phi_2=(3j_\ell''+j_\ell)/2=(3L/(2x^2)-1)j_\ell-3j_\ell'/x$.
Let $P$ be the unscaled polarization amplitude on the shifted grid,
$p_T$ its temperature scale, and let $S_0,S_1$ include the wave factors
from the first three coarse channels. Incorporate the time weights
in these fields. The same moment $M$ now appears in both spectra,

$$
\begin{aligned}
 M &= \sum_i j_\ell(x_i)P_i/x_i^2,\\
 T &= \sum_i j_\ell(x_i)(S_{0i}-p_T P_i)
     +\sum_i j_\ell'(x_i)(S_{1i}-3p_T P_i/x_i)
     +\tfrac32 Lp_T M,\\
 E &= \sqrt{6}\sqrt{3(\ell+2)(\ell+1)\ell(\ell-1)/8}\; M .
\end{aligned}
$$

A single product of the zeroth family with two sets of columns gives
the first sum and $M$ together. Another product gives the derivative
sum. This reduces four time contractions per mode and ell to three,
and the number of stored tables from three to two. No division by
$p_T$ occurs. The same products handle all tangent columns and the
long-wave complement remains native.

For analytic kernels these equations are identities. The original
three radial tables are interpolated independently at the transition
and FP32 contractions round differently. The [host run](../projection/two-radial-host.json)
therefore checks the effect in the full likelihood. At the two physical
positions, the maximum absolute score change from three tables was
$8.96\times10^{-5}$, the largest relative spectral derivative discrepancy
was $3.00\times10^{-7}$ and the largest relative smooth-force change
was $5.89\times10^{-5}$. Against the moving FP64 reference the
corresponding values were $5.21\times10^{-4}$, $2.74\times10^{-4}$
and $4.17\times10^{-4}$. The reference table bytes fell from
1,558,987,776 to 1,039,325,184. The reduced table remains an opt-in
proposal setting. Its separate speed contribution is unknown if
measured together with other projection changes.

## Reproduce

Use the [GPU environment](cu13.txt) and the same physical fixture as
the [matched driver](DISCO.md). The last arguments specify projection
width, number of wave groups, number of independent batches and solver
precisions. A group count of zero uses the original observation grid.
BASE points to the matched DISCO run. Each analysis needs the HMC and
Planck modules on the Python path. The extended run below adds the
early system, reverse optics, optical-depth and time-coordinate
changes, the double-precision Debye table and the five-field
[source and CPU dispatch](SOURCES.md) measurements. The final `bessel`
argument selects two tables for the shared path. Omit it for three.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline "$WORK/positions.npz" 4 2 6 "double single" regimes optics dynamics paired sources bessel
python -m modax_pe.compare_pipeline out "$BASE/out" comparison.json
JAX_ENABLE_X64=true python -m pytest --import-mode=importlib \
    "$HMC"/projection/test_{channels,shared_sky,two_radials}.py \
    "$HMC"/modax_pe/test_{pipeline,windows,stream,source_tiles,host_pairs}.py
```
