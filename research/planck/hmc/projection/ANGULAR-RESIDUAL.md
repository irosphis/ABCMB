# A batched Wigner transform of the lensing correction

[Original angular identities](OPTICS.md) · [Offset recurrence](ATTENUATION.md) ·
[Batched launch](ANGULAR-BATCH.md) · [CUDA inner loop](angular_sum.cu) ·
[Host comparison](residual-host.json) · [Four-way experiment](../modax_pe/residual_replay.py)

## Computation

For fixed angular geometry the lensing map applies four real-space
correlation sums to unlensed TT, TE and EE and the deflection statistics.
A zero-potential full-sky transform returns the input powers by Wigner
orthogonality. Evaluate that part analytically. For each spin combination
write the kernel as

$$
 K_\ell = A_\ell (d_\ell + R_\ell),\qquad
 A_\ell = \exp[-\ell(\ell+1)s/2],
$$

where $s$ is the deflection variance and $d_\ell$ is the zero-lensing
Wigner function. In the shear terms, $R_\ell$ includes the existing
multipole coefficients and all finite-multipole corrections. The
temperature leading coefficient in $R_\ell$ is zero. For the plus and
minus combinations the remaining leading term uses $\exp(2s)-1$.
For TE it uses $\exp(s)-1$. Form both with `expm1`.

The new inner sum evaluates

$$
 K_\ell-d_\ell = u_\ell d_\ell+(1+u_\ell)R_\ell,\qquad
 u_\ell=A_\ell-1.
$$

With $v_\ell=\exp[-(\ell+1)s]-1$ and $b=\exp(-s)-1$ the lane
updates $u_{\ell+1}=u_\ell+(1+u_\ell)v_\ell$ and
$v_{\ell+1}=v_\ell+(1+v_\ell)b$ using fused multiply-add.
Each span starts anew after 24 multipoles. A thread covers one
angle, sky and span. Adjacent threads read neighboring angles and two
skies share each block. The inverse transform adds the original TT, TE
and EE directly. Scalar unlensed BB is zero. The lens potential and its
integral are unchanged. A complete zero-potential input returns the
unlensed spectra exactly in both tested ranges.

Two choices use this calculation.

* At full range, FP64 quadrature of the unlensed projection is replaced
  by the identity. The discretized full transform has finite error, so
  the result need not be bitwise equal. The full range is the control
  for the change in arithmetic.
* At one eighth of the angular range, retain the original nodes and
  weights through $\pi/8$ and apply the same C2 taper as
  [the existing residual method](OPTICS.md) over the last fifth of that
  interval. The tail of the lensing correction is dropped. This changes
  the target numerically and needs a separate likelihood check.
  The physical motivation is the angular locality of the **change** to
  the correlation functions. No such assumption is made about the
  unlensed sky.

The new part of this work is combining ABCMB's existing residual
calculation with the batched CUDA reduction, the recurrence for the
small change in attenuation, and the shared projection in a true
Planck endpoint. The original angular expression is the JAX derivative
reference. For the residual binding the custom JVP evaluates that
reference directly at the same angles. Only the primal uses the new
CUDA kernel. Derivative timings for the seven-column CUDA kernel do
not transfer to this path.

## Host evidence

The [host reproducer](residual_host.py) uses the same CUDA inner
expressions compiled as C++ for two physical inputs, each with six
response columns. The reference calculation uses the original
unfactored JAX equations. The control uses the batched offset method.
Differences from control use a D-ell weighted vector norm. Smooth
forces weight each cosmological coordinate by its physical proposal
scale. Original SimAll tables remain in the log likelihood.

| Method | Wigner bytes | Relative power error | Relative response error | Max absolute change in log score | Relative smooth force change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Offset | 1,386,455,040 | 0 | 0 | 0 | 0 |
| Full residual | 1,386,455,040 | 1.06e-9 | 2.12e-9 | 1.12e-6 | 4.19e-6 |
| Tapered residual | 184,860,672 | 1.20e-7 | 1.20e-6 | 2.41e-4 | 3.54e-6 |

The two residual methods agreed with their same-angle JAX reference
to within 2.0e-16 on powers and 4.2e-16 on derivative columns. Neither
changed either lowE value. Tests additionally compare independent
forward and reverse differentiation on small arrays. NVRTC for SM75
reported 80 registers and zero spill bytes. These are compilation and
host accuracy results. For a full sampler the native moving fallback
keeps its original Wigner geometry, so the small table is an additional
allocation when the taper is enabled. A smaller single table cannot be
counted as an equivalent reduction in total memory.

## T4 result with Planck scores

[Checked values](residual-t4.json) · [Sampler comparison](../modax_pe/PLANCK-CHAINS.md) ·
[Source revision](https://github.com/irosphis/ABCMB/tree/383ebd6ef42f7cf0b28d5910a37b4c955a81aa6f) ·
[Report check](../modax_pe/residual_record.py)

The T4 evaluated 1,152 physical positions in 72 groups of 16. All
four projections used the same SSS perturbation history per group.
After the first 12 groups, perturbations took a mean of 325.11 ms
per group. The first call took 13.49 s for perturbations and 36.99 s
for the 224-column projection and scores, including their first-call
overhead. The table uses synchronized warm means in milliseconds.
The projection time includes full Plik TTTEEE, Commander TT and SimAll
EE. The sum excludes thermal preparation, proposals and transitions.
The four-method job reached a sampled board peak of 8,951 MiB.
That is a shared peak across methods.

| Projection | Projection and scores | Sum | Centered score RMS vs tight CLASS | Ratio to conditional DISCO |
| --- | ---: | ---: | ---: | ---: |
| Full time sum | 365.57 | 690.68 | 0.090939 | 4.39 |
| 224 time columns, full angle | 307.67 | 632.78 | 0.090939 | 4.02 |
| 224 time columns, full residual | 319.61 | 644.72 | 0.090939 | 4.09 |
| 224 time columns, tapered residual | 206.63 | 531.74 | 0.090942 | 3.38 |
| [Conditional DISCO](../modax_pe/PRIMARY-REPLAY.md) | 46.88 | 157.49 | 0.888386 | 1.00 |

The DISCO measurement uses the same input rows and JAX version on
another T4 allocation. It receives ABCMB's midpoint. It differs in
physical treatments, wave and time grids and stage boundaries.
On the schedule used in the two newest sampler runs the measured
475.29 ms gap comprises 214.49 ms of evolution and 260.79 ms of
projection plus scores. Accelerating only the latter cannot eliminate
the gap. Equating the timing ratio with a posterior speed ratio would
require comparable targets and measured sampler costs.

Relative to the 224-column full-angle projection, full residuals
won only 6 of the 60 pairs. Tapered residuals won all 60 with a
median factor of 1.491 on that stage. They saved 101.04 ms per
group, or 16.0% of the two device stages together. Even the tapered
route spends 325 ms on evolution and 207 ms on projection and scores.

| Change | Centered score RMS | Max absolute score change | Changed SimAll scores | Max absolute TE change in microkelvin squared |
| --- | ---: | ---: | ---: | ---: |
| Full time sum to 224 columns | 7.57e-5 | 4.27e-4 | 0 | 9.16e-5 |
| 224 columns to full residual | 2.72e-6 | 8.73e-6 | 0 | 3.78e-9 |
| 224 columns to tapered residual | 4.46e-4 | 9.00e-3 | 14 | 3.16e-5 |

TE errors use $D_\ell$ and remain meaningful through zero crossings.
The maximum estimated shift from the taper across 27 reweighted
means was 0.0000221 posterior standard deviations on this population.
A small mean shift does not imply identical discrete scores.
Keep the original full-angle transform for the reported chains.
No tapered chain was used to infer a constraint. The same-input
Cobaya check covered 4,608 rows. Maximum absolute differences for
Plik, Commander, SimAll and prior were 6.60e-12, 1.14e-13, 8.53e-14
and 8.44e-15. Both interfaces use clipy.

The first launch stopped during initialization. The eight-row thermal
producer was missing the external ODE option for a fixed helium
model. The measured revision includes the fix. The fiducial distances
and weights differ from the previous two-row producer by at most
2.91e-11 and 3.56e-14 respectively. The input cosmology and wave
digest match. The new reference-grid digest matches both `combined`
and `frame` on the sampling side.

## Reproduction

Use the physical pair from [the angular replay](ANGULAR-BATCH.md)
and [the population inputs](../modax_pe/PRIMARY-REPLAY.md). Install
the test dependencies and a C++ compiler for the CPU launch shim.
Pass the Planck baseline directory to the CPU scorer. The population
report uses the parent data directory for band comparisons.

~~~bash
export JAX_ENABLE_X64=true
JAX_PLATFORMS=cpu python -m projection.residual_host compute physical.npz angles
JAX_PLATFORMS=cpu python -m projection.residual_host score angles "$DATA/baseline"
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" regimes replay.npz --residual-replay
JAX_PLATFORMS=cpu MODAX_TARGET=cpu python -m modax_pe.primary_report \
    out "$PAIRED" "$TIGHT" comparison.json --bands-data "$DATA"
~~~

For the optional sampler setting, append `--lens-residual 1.0`
or `--lens-residual 0.125` to the shared-grid
`--endpoint-sky ordered-offset-batch` command in the
[run guide](../modax_pe/RUN.md). The setting affects only the
common-grid acceptance endpoint. A row outside its radial margin still
uses the original full-angle moving integration. Geometry, angular
weights, method and range enter the run records. Both controls remain
opt-in. A physical score replay alone cannot establish a posterior error.

To verify the run, use the isolated CPU reference environment in
[the run guide](../modax_pe/RUN.md) and set `CPU_PYTHON` to its
Python executable. `PREVIOUS` is the extracted source-product
replay. `commit.txt` contains the revision of the GPU run. The
second command checks the per-file coverage, maxima and both grid
digests using NumPy.

~~~bash
CLIPY_NOJAX=1 "$CPU_PYTHON" -m reference.verify_saved "$DATA" cobaya.json \
    out/regimes/{separate32,time224,residual,window}_*.npz
python -m modax_pe.residual_record "$PREVIOUS/out/regimes" out/regimes \
    comparison.json cobaya.json commit.txt residual-t4.json
~~~

### Private replay records

Extract all parts of each run into its own directory. The four-way
run includes `results/comparison.json`, `results/cobaya.json`,
`run/commit.txt` and `out/regimes`. Verify the supplied manifest.

**Four angular projections**

[Part 1 of 4](https://drive.google.com/file/d/1DvUHSIOK0xEXE7quqcgAOOsMCumP8_X2/view) ·
[Part 2 of 4](https://drive.google.com/file/d/1Xg7ie6p_VPfQZU7KCIyCGDyBTO2Q62cg/view) ·
[Part 3 of 4](https://drive.google.com/file/d/1EoFbebvdvXBF3GMj5OyzzcgnSbPw0jTJ/view) ·
[Part 4 of 4](https://drive.google.com/file/d/1vMSFFI09L0BAHUIvE7K6L6DnoS07Io96/view)

**Previous source products**

[Part 1 of 4](https://drive.google.com/file/d/1tTmXegxV3LJeDnnFsyeSZFA5wXf6uiOf/view) ·
[Part 2 of 4](https://drive.google.com/file/d/1_O5-rX1Ns8QWnEsRuN9jNzCxbHyy7uFM/view) ·
[Part 3 of 4](https://drive.google.com/file/d/1OWfD8T64sZUInZamOBwM9Z2Lr3Xwfek9/view) ·
[Part 4 of 4](https://drive.google.com/file/d/1jKRa8bloIljNEmHVONhFG_3icxYqnIGX/view)
