# Separating full-angle lensing by multipole and sky separation

[Algebra](angular_blocks.py) · [CUDA](angular_sum.cu) · [Derivative rule](angular_ffi.py) · [Physical replay](angular_bench.py) · [Score](angle_scores.py)

For $p=\ell(\ell+1)/4$, the four correlations in the linear ABCMB
lensing map have the form

$$
 \xi_a(\mu) = \sum_\ell P_{b(a),\ell}\, e^{-2p s(\mu)}
   \sum_{j\in J_a} d^{\ell}_j(\mu)\, M_{aj}(p)\, A_{aj}(s(\mu),g(\mu)).
$$

$P$ includes the usual $(2\ell+1)/(4\pi)$ weight. $s$ and $g$ are
the variance and shear from the same two deflection contractions as
in the [original full map](angular.py). For example the temperature
bracket is

$$
 d_{00}^\ell(1+p^2g^2)+d_{1,-1}^\ell(2pg)
    +d_{2,-2}^\ell p(p-\tfrac12)g^2 e^s .
$$

Twelve real multipole weights and fourteen angular factors suffice for
all four brackets. The only remaining two-dimensional exponential
depends jointly on $p$ and $s$. The Wigner table, all 3,833 quadrature
nodes, all input multipoles from 2 through 3762, the lensing potential
and the inverse transform are retained. There is no small-angle cutoff.
The operation order and hence floating-point rounding can change.

* **control** uses the original full FP64 angular transform and
  [shared local derivatives](RESPONSE.md) for the joint measurement.
* **factored** keeps the same tiled driver with the factored brackets.
* **separate** combines the two linear deflection contractions over
  all tiles before the nonlinear block. Four full-grid reductions
  apply the inverse transform afterwards.
* **fused** runs one CUDA thread per angle and 24-multipole interval,
  producing four partial sums. Adjacent lanes read adjacent angles
  from each of the twelve families. For this path the custom JVP
  still evaluates the directional derivatives with the factored JAX
  equations. It can repeat work done in the value kernel.

Geometry is fixed. Differentiation acts on TT, TE, EE and the physical
potential. All four operations are opt-in experiments. A faster single
stage would have to survive inclusion in the complete projection and
acceptance test before changing the inference recipe.

## Physical replay

The [archived pair](RESPONSE.md) includes both physical input spectra
and six directional columns. In a CPU process with x64 enabled, the
two JAX rearrangements gave relative errors below $3.7\,10^{-14}$ for
the value and $2.1\,10^{-13}$ for the derivatives. These are the
largest D-ell weighted L2 ratios over cosmologies and directions with
the four channels concatenated. The maximum absolute change in total
Planck score was $6.23\,10^{-11}$ or smaller. The scaled smooth
gradient changed by at most $5.0\,10^{-12}$ in relative norm. No
raw SimAll term changed. A separate Cobaya process using clipy verified
the 12 saved scores to within $3.19\,10^{-12}$ per component.
The two codes share the likelihood implementation.

The [CPU tests](test_angular_ffi.py) also execute the CUDA loop body
as C++ for short, complete and partial multipole groups and compare
automatic differentiation in both directions using a pure JAX stand-in
for the launch. The SM75 compiler used 72 registers and reported no
spills for the value kernel. These checks do not time the GPU.

Use the [physical environment](../modax_pe/PLANCK.md). Set DATA to
the Planck data root, and put HMC, its parent and the repository on
PYTHONPATH. The output directory should be empty.

```bash
export JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m projection.angular_bench physical.npz out/angles --count 12 --cuda
JAX_PLATFORMS=cpu python -m projection.angle_scores out/angles "$DATA" scored
# In the separate Cobaya reference environment
CLIPY_NOJAX=1 python -m reference.verify_saved "$DATA" checked.json scored/*.npz
```

For CPU algebra only omit the CUDA flag and set JAX_PLATFORMS=cpu.
Compilation, first use, geometry setup and dynamic binding are recorded
separately. Repetitions alternate order with a rotating start, synchronize
the device and compare each output against its first call outside the
timed region.
