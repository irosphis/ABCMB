# Direct solves for perturbation sensitivities at Kvaerno5 stages

[Measurements](implicit/RESULTS.md) · [Experiment script](run_forces.py) · [Solver changes](../../../abcmb/utils/fixediter_kvaerno5.py) · [HMC method](METHOD.md)

## Motivation

In the [earlier L4 experiment](RESULTS.md), gradients raised the cost of a two-chain evaluation from 19.32 to 89.37 seconds. Perturbations accounted for 95% of the increase. Each attempted time step in the fixed-iteration solver has one explicit stage followed by six implicit stages. Each implicit stage performs six chord iterations with the same preconditioning matrix. The original path propagated tangents through all 36 iterations using the solver's existing rule for freezing the preconditioner.

We retain the forward iterations, error control, RSA switching, and dense output. With `implicit_jvp=True`, JAX uses a custom first-order forward differentiation rule. It supports only the standard linear scalar perturbation hierarchy on this research branch with `hierarchy_schur=True`, a full state Jacobian, and fixed-count chord iterations. The switch is off by default.

## From stage equations to implementation

In this section $h$ denotes the integration step size and $f_i$ the slope of stage $i$. At fixed wavenumber, time, and background, the perturbation right-hand side $F$ is linear in the state. With $A_i=\partial_y F(t_i,y_i,p)$, we have

$$
f_i=F(t_i,y_i,p),\qquad
y_i=y_0+h\sum_{j\le i}a_{ij}f_j,\qquad t_i=t_0+c_i h.
$$

First treat all stage slopes as constants and compute

$$
b_i=D F\left(t_i, y_0+h\sum_{j\le i}a_{ij}\operatorname{stop}(f_j),p\right).
$$

Here $D$ is the total derivative in a given parameter direction. It propagates tangents of the background, parameters, initial state, stage times, and step size. One vectorized call computes all seven $b_i$. Restoring the stage dependencies gives $df_0=b_0$ for the initial stage. The remaining stages have Kvaerno5 diagonal coefficient $\gamma=0.26$, giving

$$
M_i df_i=b_i+h A_i\sum_{j<i}a_{ij}df_j,\qquad M_i=I-\gamma h A_i.
$$

Set $r_i=\sum_{j<i}a_{ij}df_j/\gamma$ and use $I-M_i=\gamma h A_i$ to obtain

$$
df_i=M_i^{-1}(b_i+r_i)-r_i.
$$

This removes one explicit matrix-vector product with $A_i$. The forward solver supplies the Schur factors for the first implicit stage. The last two stages coincide in time, leaving only four additional times to factor. The code uses `vmap` to build those four sets of factors in parallel and shares them across parameter directions. The six sensitivity solves remain sequential. Finally, the code propagates the recovered slope derivatives into the end-of-step state and the $h f_i$ values Diffrax uses for output interpolation.

## Compressing the matrices at four additional times

The 103 states comprise 25 core variables and 78 higher multipoles in six hierarchies. Each hierarchy block is tridiagonal, so each row depends on at most three consecutive high multipoles. We color the columns modulo 3 starting at the head of each hierarchy. Different hierarchies do not couple directly, and each interface row of the core reads only the first variable of one hierarchy. Each color therefore needs one derivative direction. The 25 core variables retain individual directions.

At each additional time, compression reduces the state Jacobian from 103 directions to 28. This groups state columns and preserves derivatives for all six cosmological parameters. The forward chord iterations still use the full state Jacobian. Model preparation checks the allowed sparsity pattern and color conflicts. The solver checks the first full matrix during stepping. Grouping assumes the supported species retain that structure at other stages. Custom nonlinear right-hand sides fall outside its scope.

Let the first variable of hierarchy $j$ couple to core variable $p_j$ with coefficients $u_j,v_j$ in the two directions. Partition the stage matrix into core $H$ and tridiagonal hierarchy blocks $T_j$. With $w_j=T_j^{-1}e_1 v_j$, elimination changes only a few diagonal entries of the core matrix,

$$
S=H-\sum_j u_j(w_j)_1 e_{p_j}e_{p_j}^{\mathsf T}.
$$

For a right-hand side $(b_c,b_j)$, first compute $z_j=T_j^{-1}b_j$, then use back substitution,

$$
x_c=S^{-1}\left(b_c-\sum_j u_j(z_j)_1e_{p_j}\right),\qquad x_j=z_j-w_j(x_c)_{p_j}
$$

Both implementations use the same elimination formula with device-specific linear algebra routines.

| Model option | Implementation for the additional stages |
|---|---|
| `implicit_jvp=False` | Default differentiation through successive chord iterations |
| `implicit_jvp=True` | Full Jacobian and Schur factorization at each time |
| `implicit_jvp="banded"` | Grouped derivatives with direct storage of three diagonals, tridiagonal solves for high multipoles, and LU for the core. Tested on CPU. |
| `implicit_jvp="packed"` | Grouped derivatives with blocks of order at most 15 reconstructed from the diagonals, batched inversion, and stored core back-substitution coefficients. Tested on GPU. |

The packed path still stores local dense factors. It avoids the full matrix of order 103 at the additional times. The wavenumber range, integration tolerances, and multipole cutoff are unchanged.

## Numerical interpretation and limitations

When chord iteration converges to a root of the stage equation, the formulas above give the derivative of that implicit root. A finite iteration count generally leaves a residual, so direct sensitivities can differ from discrete derivatives of the original algorithm. Diffrax's adaptive stepping affects both. The chord convergence contribution to local error serves only forward step control. We supply no new sensitivity for that term. This method targets first-order spectrum derivatives. Higher derivatives and reverse mode remain unverified.

The [tests](../../../pytests/test_implicit_jvp.py) use a stiff time-dependent linear system and an independent dense stage solve. They cover the initial state, step size, start time, physical parameters, seven interpolation slopes, and both unrolled and looped execution. Results for ABCMB itself are reported separately. HMC still uses the smooth terms to generate proposals and the full target including the original SimAll EE for acceptance.

## Reproduction

Run from `research/planck` in the [specified environment](README.md). The CUDA comparison shares the background, spectrum projection, and likelihood functions within a process. Only perturbation evolution switches back to differentiation through the original iterations. First run HMC with the new algorithm, then evaluate the old algorithm at exactly the same starting positions and integration substeps. These commands omit the random walk and reuse existing finite differences.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
export JAX_PLATFORMS=cuda,cpu
python hmc/run_forces.py --paired-implicit --rounds 2 --data data --out matched/out
python hmc/paired.py matched/out
python hmc/run_forces.py --implicit-mode packed --rounds 1 --positions-from matched/out --data data --out packed/out
python hmc/paired.py matched/out --candidate packed/out
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/replay.py --data data --out matched/out
python hmc/replay.py --data data --out packed/out
python hmc/paired_cpu.py matched/cpu
python hmc/paired_cpu.py matched/banded --mode banded
python -m pytest -q ../../pytests/test_implicit_jvp.py ../../pytests/test_hierarchy_schur.py ../../pytests/test_linear_stages.py
```
