# Precision of the implicit perturbation solves

Choose the arithmetic with `Model(hierarchy_schur=True, linear_precision="mixed", ...)`
or pass `--linear-precision mixed` to `hmc/run_forces.py`. The default stays
`fp64`. Use the same setting in both the forward and differentiated solves.
The banded and packed JVP implementations use different factors and reject
reduced precision.

| linear_precision | High multipole blocks | Schur complement and top rows | Physical RHS, residuals and controller |
|---|---|---|---|
| fp64 | FP64 | FP64 | FP64 |
| mixed | FP32 | FP64 | FP64 |
| fp32 | FP32 | FP32 | FP64 |

The last row means FP32 **linear algebra**. All modes construct the
dimensionless matrix $M=I-\gamma\Delta t\,\partial f/\partial y$ in FP64,
check its sparsity there, and cast at the factorization boundary. The effect
on the returned correction is fed back into the original FP64 chord iteration.
The embedded error estimate and convergence penalty still see the physical
residual. The implicit forward sensitivity uses the same arithmetic as the
primal linear solve. Its error can accumulate even at unchanged step counts.
No tolerance, iteration count or grid setting is relaxed.

For the partition into core variables and high multipoles,

$$
M=\begin{pmatrix}B&U\\ V&T\end{pmatrix},\qquad
S=B-U T^{-1} V.
$$

The mixed option evaluates the independent tail inverses, their port
couplings and local corrections in FP32. It assembles and factors $S$ and
applies the core rows in FP64. This protects the stiff photon-baryon
coupling and leaves the effect of tail rounding measurable. FP32 matrix
products request JAX's highest precision to avoid automatic TF32 products.

## Why the physical units matter

ABCMB stores $G/c^2=1.18980205\times10^{-40}$ in its chosen units.
This is below the smallest normal FP32 value. Its $\hbar^3$ is about
$2.85\times10^{-46}$, below even the smallest positive FP32 subnormal.
On the CPU used here, JAX 0.8.1 returned zero for the cast gravitational
constant, and $(H_0/h)^2/(G/c^2)$ became infinite. The FP64 value is
about 88272.29. This is a concrete failure of a global cast. A broader
single-precision implementation needs scaled quantities, for example
precomputed density ratios, and independent checks of cancellations and
sensitivity errors. This is an observation about the implementation.
It does not establish the original authors' motivation.

DISCO-EB also [enables x64](https://github.com/cosmo-sims/DISCO-EB/blob/adb5458e68d74031578db55fc96005b789fc0e00/src/discoeb/_jax_config.py)
for setup and [selects single precision](https://github.com/cosmo-sims/DISCO-EB/blob/adb5458e68d74031578db55fc96005b789fc0e00/src/discoeb/solver/_kernel.py#L218-L226)
inside the ODE kernel. Its projection tables have their own dtype.

## Reproduce the numerical check

Use the [Planck environment and data](../README.md). From `research/planck` run

```sh
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_FLAGS=--xla_cpu_enable_fast_math=false
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
unset CLIPY_NOJAX
python hmc/precision/check.py --data data --out precision-check
python hmc/precision/compare.py precision-check --output precision.json
```

The two input cosmologies are the seeds from the frozen T4 fixture.
This check holds the background and projection implementation fixed.
It evaluates the complete Planck target with the original lowE lookup.
The force excludes lowE. Do not use a comparison of two points to infer
a bound on parameter bias or a speedup.

## Results on the CPU

[Raw comparison](measurements.json) · [Tested source](https://github.com/irosphis/ABCMB/commit/8080a00877cb94064bb974bc3ea23a8038cd1c51)

The check ran on an AMD EPYC 9V74 host with a four-core quota, JAX 0.8.1,
200 perturbation modes, 2,496 transfer modes, FP64 background and lensed
TT, EE, BB and TE through 2,508. Both cosmologies were evaluated with the
27-parameter Planck target. Each row reports the maximum over the pair.
Relative L2 errors of spectral derivatives are taken per parameter and
spectrum, over multipoles. Relative force errors compare the six components
after multiplying by the fixed input scales.

| Schur arithmetic | Absolute Planck log likelihood shift | Relative L2 spectral derivative error | Relative L2 force error |
|---|---:|---:|---:|
| Mixed | 8.66e-6 | 2.40e-6 | 3.44e-6 |
| FP32 | 5.64e-6 | 2.16e-3 | 4.35e-6 |

The worst FP32 derivative is TE with respect to the physical cold dark
matter density in the first cosmology. Its largest absolute deviation is
at multipole 2. The maximum relative L2 error in TE derivatives above
multipole 29 is 6.94e-5. Neither low-multipole likelihood reads TE.
The SimAll lookup was unchanged in both runs. This is one reason to
check all derivatives in addition to the scalar likelihood. Retain FP64
as the reference and prefer mixed over single precision for further
gradient benchmarks. These CPU data do not establish GPU performance.
