# Distinguishing physics, interpolation and execution costs

[Measured times and score shifts](MATCHED.md) ·
[Matched driver](force_pairs.py) · [DISCO reader](disco_planck.py) ·
[Full-score comparison](compare_disco.py) · [Linear optimizations](compare_linear.py)

## What can be compared

The unit of work is eight distinct 27-coordinate physical positions.
The two programs compute lensed TT, EE, BB and TE up to at least 2508.
They share Plik TTTEEE, Commander TT, the original SimAll EE table and
the priors. No reconstruction data enter either. A value call returns
all four score terms. A joint call also returns six physical spectral
derivatives and the 27-dimensional smooth force. The extra SimAll
secant is outside the timer. No sampling steps enter this measurement.

The physical comparison is conditional on ABCMB's optical-depth inverse.
DISCO takes a redshift. It receives the same midpoint $z$ and four
physical tangent components $z_{,i}$, including the response to $\tau$.
For an output $u$ its derivative in physical coordinates is

$$
D_i u=\left.\partial_i u\right|_z+\partial_z u\,z_{,i}.
$$

The first term is zero for the optical-depth coordinate. The primordial
directions first enter the projection. DISCO does not pay for the supplied
inverse. A fresh ABCMB solve pays for its own inverse in every call.
The timing comparison therefore understates the cost of an independent
DISCO implementation of the same uniform-h, optical-depth model.

* **Physical equations.** The DISCO reference uses LCDM_MNU with RSA,
  the package CMB source weights and its own thermal and lensing models.
  ABCMB keeps its own hierarchy, HyRex, switches and linear-matter Limber
  potential. Both use one 0.06 eV massive species, but the radiation and
  recombination details do not coincide. Comparing their predictions
  addresses model and numerical differences together.
* **Numerical work.** A separate timed DISCO solve on the 200 ABCMB
  modes removes the difference in wavenumber inputs. It still uses its
  own 600 save times, states, closures and controller. That output is
  excluded from the native DISCO spectra. ABCMB stores 25 fields at
  each of 500 times. The reference emits seven fields. A trial count
  is an incomplete measure of SIMT work, as in the earlier
  [wave study](../forward/COUNTS.md).
* **Implementation.** The two ABCMB integrations isolate FP64 and the
  [single precision rewrite](FP32.md). The latter is a candidate for
  proposals. Each has full and mixed projection scores. The extra
  [factorization](../projection/CHANNELS.md) leaves the moving mixed
  quadrature unchanged. Both ABCMB processes use the uniform-grid HyRex
  rate calculation. New runs can use the separate binary switches in
  the Python driver. The default ABCMB API is unchanged.
* **Device execution.** Both integrations take eight rows together.
  ABCMB prepares and projects successive pairs. DISCO projects eight
  rows in value mode and pairs in joint mode. All output arrays and
  physical derivatives are synchronized on the same GPU. The two
  processes use the same JAX and modax releases and separate caches.
  DISCO uses its original installed controller. ABCMB uses the
  pinned step ceiling. Score times include their derivative contraction
  where active. ABCMB's projection interval also includes decoding
  histories, checking mode status and joining the pairs.

The first two batches are excluded from the reported warm means. Retain
the first calls, setup, per-stage distributions, allocator peaks and
board samples. The factored paths run after the base paths, so they can
reuse compiled upstream stages. Compare their warm variations to judge
the effect of shared code and possible thermal drift.

## Environment and commands

Add [two pinned packages](disco-cu13.txt) to the [CUDA lock](cu13.txt)
in the same installation. DISCO-CMB 1.1.0 requests a newer gather
keyword than JAX 0.8.1 implements. The isolated reference drops
`wrap_negative_indices=False` at the two in-bounds gathers only.
The time stencil clips its indices by construction. The reader checks
the Limber windows at runtime. The installed source, modax, JAX itself
and the ABCMB processes are untouched. On a CPU trace with 108 modes
and 160 times the resulting projection and all six directions lowered
with shapes (8,4,2509) and (6,8,4,2509).

Use the [posterior fixture](ENSEMBLE.md) and a fresh working directory
with GPU telemetry recorded in out/gpu_samples.csv. Follow the
[matched force protocol](FORCES.md). The last argument enables DISCO,
the factored pass and six fresh value batches. Stride 1 requests all
384 joint positions. Stride 8 requests 48 for a shorter calculation.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" forces "$WORK/positions.npz" 1 1 disco
python -m modax_pe.compare_forces out forces.json
python -m modax_pe.compare_disco out disco.json
python -m modax_pe.compare_linear out linear.json
```

Inspect solver statuses, table jumps and matched Planck offsets in
addition to elapsed time. Speed ratios are for this conditional
comparison, and do not predict a ratio of independent samples per second.

## Read the bottleneck on the same inputs

[attribution.py](attribution.py) uses the same four measured batches for
each calculation after two excluded batches. It checks the positions
bit for bit. Each total consists of external preparation, evolution,
projection, score and measured residual time. Preparation in the
[overlapped path](SKY.md) includes only visible waiting and transfer.
The reference includes its own background in evolution. In particular,
a zero in its preparation column does not imply a free background.
The optical comparison includes the reconstruction of ABCMB output
tables. DISCO writes more specialized sources in the solver itself.

The difference in each column retains its sign. Their sum is the
time gap. A stage share can exceed one when a different stage offsets
the improvement. Changing the ODE precision alone tests a different
question from factoring the source or precomputing the spline maps.
The four shared rows of timing data make the measured differences
additive. They cannot remove clock variation or separate all the
differences in the physical models. The larger sample in the matched
driver remains useful for estimating the warm spread and numerical
residuals. In particular, these costs exclude an HMC acceptance test.

Run from the matched comparison with an optional second set of timings.
The last command requires the independent [CLASS resolution runs](../reference/RESOLUTION.md).
It compares all 384 physical scores with the tighter reference and
reports signed reweighted shifts, absolute spectra by band and TE
differences scaled by the positive TT/EE envelope at TE zeros.

```bash
python -m modax_pe.attribution out stages.json
python -m modax_pe.attribution out shared.json --candidate "$PIPELINE/out"
python -m modax_pe.plot_stages shared.json ABCMB-T4-stages
python -m modax_pe.compare_target "$BASE" "$TIGHT" out matched.json --data "$DATA"
```
