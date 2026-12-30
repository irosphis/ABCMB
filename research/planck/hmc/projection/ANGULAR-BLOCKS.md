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

## Propagating six physical columns in the same traversal

The [joint kernel](angular_sum.cu) retains the four brackets $B_a$ in
registers. For a fixed angle, let $u=2p$ and $K_a=e^{-us}B_a$. The
direct contractions $C_{j,a}$ use the original power for $j=0$ and
its six directional derivatives for $1\le j\le 6$. They share $K_a$.
Two further contractions use only the original weighted power,

$$
 S_a=\sum_\ell P_{b(a),\ell}e^{-us}
      (\partial_s B_a-uB_a),\quad
 G_a=\sum_\ell P_{b(a),\ell}e^{-us}\partial_g B_a .
$$

The [JAX wrapper](angular_columns.py) first takes the two derivatives of
the fourteen coefficients at the angular nodes. The CUDA code only has
to propagate them through linear combinations and the common attenuation.
After summing multipole intervals, the directional correlations are

$$
 \mathrm d_j\xi_a=C_{j,a}+S_a\,\mathrm d_j s+G_a\,\mathrm d_j g .
$$

This also works at zero shear. No division by $g$ occurs. There are
36 partial sums per lane for the six-direction build. The SM75 compiler
reported 251 registers and no spills. The higher register count limits
the number of active warps. The joint path implements explicit
first-order columns. Use the JAX map for transformations that require
higher derivatives. In the standalone probe **columns** and **fused**
use the same value kernel at distinct positions in the order.

The CPU host replay of the CUDA body through the JIT call graph produced
maximum relative D-ell changes of $8.05\,10^{-14}$ for the value and
$9.47\,10^{-13}$ for the six columns. The maximum absolute change of the
total log target was $2.66\,10^{-10}$ or less with no SimAll changes.
The largest relative smooth force difference was $1.72\,10^{-11}$.
The separate Cobaya run checked 20 component vectors to $3.19\,10^{-12}$.
For the full pair replay with a C++17 compiler and pytest installed,

```bash
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu
python -m projection.test_angular_ffi physical.npz host-all
python -m projection.angle_scores host-all "$DATA" host-checked
```

### Production integration points

The [moving sky](moving_angles.py) uses ABCMB transfer powers and the
same potential integral on each physical history. The split HMC driver
and direct gradient driver accept `--endpoint-sky ordered-factored`,
`ordered-separate` and `ordered-fused`. Each selects [ordered radial
evaluation](RECIPROCALS.md) and a full FP64 angular map. On the direct
path the first two share the two local responses through JAX and the
third uses the explicit columns. For the FP64 endpoint of a split run
only the value kernel is used. These options leave the mixed proposal
solver unchanged. The option string is part of the restart contract.

To time these inside a complete moving projection use the same command
as [the panel experiment](PANELS.md), changing the final argument
from `blocks` to `angles`. The extra arms all reuse the ordered
radial coefficients. The `response` arm retains the original kernels
with the local response rule enabled for derivatives. The `fused` arm
uses explicit CUDA columns for derivatives. Two more variants apply
[the potential sweep](LIMBER-SWEEP.md). Each adjacent pair of
batches runs in opposite order. The radial stage profile measures only
the six distinct radial algorithms.

## Full-angle replay on a Tesla T4

[Measured arrays and errors](angles-t4.json) · [Evaluated tree](https://github.com/irosphis/ABCMB/tree/bd3c4ace665c37b42598f4479204774489cd17ff) ·
[Potential calculation](LIMBER-SWEEP.md)

We replayed two saved physical power spectra and six cosmological
columns on the same T4. The numbers below are **milliseconds per pair**.
Each median uses twelve synchronized warm calls, alternating the order
and rotating the starting implementation. Ratios are medians of paired
ratios against the corresponding control. Timing excludes the initial
compilation, geometry preparation (1.12 s), CUDA binding (8.16 s) and
checks on the resulting arrays.

| Implementation | Value | Joint | Value ratio | Joint ratio |
| --- | ---: | ---: | ---: | ---: |
| Control | 66.55 | 245.64 | 1.00 | 1.00 |
| Factored | 63.14 | 191.01 | 1.05 | 1.28 |
| Separate | 57.26 | 191.04 | 1.17 | 1.28 |
| Fused primal | 30.75 | 186.61 | 2.18 | 1.32 |
| Explicit columns | 30.81 | 70.17 | 2.18 | 3.51 |

Fusing only the primal saves 36 ms in the value case. Once derivatives
are required, executing each power direction through a separate
contraction still costs most of the interval. Sharing the input Wigner
tiles, local response terms and deflection dependence across the six
columns saves another 116 ms per pair. This makes the explicit column
path useful in a direct FP64 gradient trajectory. A split trajectory
with a value-only FP64 endpoint benefits from the primal kernel.

The explicit columns changed the relative spectral derivative norm by
at most $5.97\times10^{-13}$. The larger of the two scaled force
differences was $7.77\times10^{-12}$ in relative norm. Across all
variants the largest absolute change to the total Planck log likelihood
was $2.02\times10^{-10}$. All SimAll values matched. The CPU
Cobaya/clipy check of 20 scores agreed within $1.82\times10^{-12}$
per component. The same two rows are reused here. The complete moving
projection on different physical states is reported in [the joint
comparison](PANELS.md).
