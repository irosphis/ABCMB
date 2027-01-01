# Four transfer derivatives for six cosmological directions

[Transfer code](packed_bands.py) · [Banded geometry](COMPACT.md) ·
[Paired GPU trial](../modax_pe/packed_trial.py) · [Previous measurements](../modax_pe/BAND-FORCE.md)

The [five-field response](../modax_pe/LIVE-SOURCES.md) uses the packed
transfer in both arms to isolate the cost of reading the physical history.

## Motivation

The six sampled coordinates are physical baryon density, physical
cold dark matter density, $h$, optical depth, log primordial amplitude
and scalar tilt. In linear scalar theory the first four determine the
transfer functions. All six determine the power spectra. The current
[banded reference](compact_response.py) pads the source derivatives
with two zero directions before taking six JVPs through the optical
operator. The compiler may eliminate some of the zero work.

The experimental path carries one primal and four tangents across
the large source and radial contractions. It rejoins the other two
directions at the wave integral. It reuses the existing
[shared interpolation](shared_sky.py), [in-tile reduction](wave_sum.py)
and [angular lensing](compact_lens.py). The perturbation equations,
sampled wave numbers, observation times and angular supports are
unchanged. This option is restricted to the fixed LCDM and linear
matter settings of the banded comparison.

## Chain rule

Within a fixed interpolation stencil let $s$ be the per-cosmology
radial scale, $F$ a source matrix and $M(s)$ the moving wave operator.
For each dynamical direction $j$ the transfer input is

$$
 X=M(s)F,\qquad X_j=M(s)F_j+s_j M'(s)F.
$$

One matrix product accepts the five blocks $[F,F_1,\ldots,F_4]$.
A second product supplies $M'(s)F$ once per cosmology. Computing
$M'(s)$ by a JVP along an all-ones vector is valid because rows are
independent. A change in a single scale cannot affect another row.
The operation includes the moving wavelength factors for the velocity
and polarization channels. A fixed time projector also commutes with
the column packing. The radial products still use FP32. Their input
geometry and returned spectra use FP64. Product grouping can change
roundoff, including in the fiducial-transfer solution.

With tabulated transfer nodes $k_i$ and full-grid trapezoid widths
$\Delta k_i$, the weights are

$$
 w_i=4\pi\frac{\Delta k_i}{k_i} A_s
             (k_i/k_*)^{n_s-1}s^{1-n_s}.
$$

In particular, for $a=\ln(10^{10} A_s)$, the direct weight responses
are $\partial_a w_i=w_i$ and
$\partial_{n_s}w_i=w_i\log[k_i/(s k_*)]$. The scale response for
a dynamical direction adds $w_i(1-n_s)s_j/s$. The implementation takes
the six JVPs of these inexpensive one-dimensional weights directly.
For $X,Y\in\{T,E\}$,

$$
 D_j C_\ell^{XY}=\sum_i (D_j w_i)T_{\ell i}^X T_{\ell i}^Y
   +\sum_i w_i[(D_jT_{\ell i}^X)T_{\ell i}^Y
                      +T_{\ell i}^X (D_jT_{\ell i}^Y)] .
$$

The second sum vanishes only for the last two directions. The
potential and the final lensing map still carry every derivative.
This matters for the amplitude of lensing-induced BB power. A model
with primordial feedback on the transfer equations would require a
different direction mask.

## Cost and evidence

The previous eight-row measurement spent 0.23104 s of a 1.28172 s
device-stage total on projection and score. If that whole section
scaled as five columns instead of seven, the ratio would be 1.054.
Only some work follows that scaling. The map reuse changes the
arithmetic and memory cost as well. This is a sizing calculation.
No GPU improvement has been measured for this implementation.

A reduced double-precision check with six-point polynomial stencils,
nonuniform power weights, three primary spectra and four dynamic
directions gave a maximum relative difference of $2.82\times10^{-9}$
against centered finite differences across the six coordinates.
It ran separately from JAX and excluded lensing and the physical
solver. The Python tests and paired GPU run remain unexecuted.
The default sampler still uses the reference operator.

The reduced check used 23 geometric wave numbers between 0.002 and
0.224 and the 17 interior stencils from indices 3 through 19, each
with six sites from $i-3$ through $i+2$. The inputs were the original
row from [the thermal audit](../modax_pe/thermal-neighbours.json).
It used $s=1.006+0.001\sum_{j=1}^4 \sin p_j$, with the first four
physical parameters in the order above. For each of six output
indices $m=0,\ldots,5$ and each site $q$, define $z=150q+m$ and
$F(z)=\sum_{j=1}^4\sin(jp_j+z)$. Interpolate $F\sin(0.8z)$ and
$F\cos(0.3z)$ at $k_i/s$ to make the two transfers, using physical
$k$ as interpolation coordinate. The pivot was 0.05. Use centered
steps of $10^{-3}$ times $(0.00015,0.0014,0.006,0.008,0.016,0.0044)$
and take one relative Euclidean error for each stacked TT, TE, EE
derivative.

## Reproduce the comparison

Use the [locked environment and 48-row selection](../modax_pe/BAND-FORCE.md).
The input file contains the parent bank from which these rows are
selected. Start from a new experiment directory. The physical
kernel is the anchored reference with the exact passive optical-depth
shortcut enabled in both arms.

The suite can run the paired comparison directly in an empty directory
with the same environment and kernel cache as the other band trials.
Run `bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" packed-force "$POSITIONS"`.
For a manual run the equivalent stages are below.

~~~bash
export PYTHONPATH="$REPO:$REPO/research/planck:$HMC"
export JAX_ENABLE_X64=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false ABCMB_MODAX_CACHE=1
unset CLIPY_NOJAX
JAX_PLATFORMS=cpu MODAX_TARGET=cpu python -m pytest -q \
    "$HMC/projection/test_packed_bands.py" "$HMC/modax_pe/test_packed_trial.py"
mkdir -p out scratch
JAX_PLATFORMS=cpu MODAX_TARGET=cpu python -m modax_pe.step_limit scratch/band-src \
    --step 0.03 --selected-saves --probe-window --probe-directed --stage-storage
export PYTHONPATH="$PWD/scratch/band-src:$PYTHONPATH"
export MODAX_TARGET=cuda NUMBA_CACHE_DIR="$PWD/cache-band"
JAX_PLATFORMS=cpu python -m modax_pe.prebuild together out/compile_together.json
JAX_PLATFORMS=cuda,cpu python -m modax_pe.packed_trial "$POSITIONS" "$DATA" out/packed
~~~

Each of six groups evolves eight distinct physical positions once.
Both optical methods receive exactly the same 25 moments, moving times
and four dynamical sensitivities. Each group uses ABBA or BAAB ordering.
The first two groups are excluded from warm summaries. Each timed call
returns the spectra, score components, 27 smooth derivatives and all six
spectral columns. The original SimAll table enters the value only.
The trial records first calls, JAX temporary bytes, synchronized times,
three physical finite-difference radii, absolute TE errors, table-bin
changes and gradient discrepancies. Repeated calls must agree within
each method. Keep the original operator until measured costs and these
checks support switching.

## Recompute the paired comparison

Use both GPU outputs from one session. For the five-field trial replace
`standard packed` with `packed sources`. The unmodified lowE table enters
the three saved likelihood components. The independent CPU process
also checks that the joint prior was counted once.

~~~bash
for arm in standard packed; do
    CLIPY_NOJAX=1 "$CPU_PYTHON" -m reference.verify_saved "$DATA" \
      "$arm-cobaya.json" out/packed/"$arm"_*.npz
done
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu MODAX_TARGET=cpu \
  python -m modax_pe.packed_results out . optical.json
~~~

The [reader](../modax_pe/packed_results.py) recomputes differences from
the complete physical arrays, compares work counters, checks observation
and parameter order, reconstructs the warm paired timings, and records
sampled device peaks separately from JAX temporary allocations. It
checks the analytic gradient of the first row against the recorded
finite-difference summary. Repeating the perturbed solves requires
rerunning the GPU trial. No gradient of the SimAll lookup is used.
