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
