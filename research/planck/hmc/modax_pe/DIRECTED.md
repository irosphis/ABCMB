# Sparse elimination along directed couplings

[Permutation and layout](directed.py) · [Tests](test_directed.py) ·
[Work and host evidence](directed-host.json) · [Isolated build](step_limit.py)

## Why the graph matters

A perturbation may respond to a metric or fluid variable without
feeding back into its equation. The matrix of one Rosenbrock step
$G=I/(\gamma h)-A$ is consequently nonsymmetric. The default modax
0.9.0 ordering uses approximate minimum degree (AMD) on the union of
the sparsity pattern with its transpose. This is a practical bound
on fill. It treats one-way dependencies as two-way dependencies.

For a remaining pivot $k$, let $I_k$ contain the other rows with a
nonzero in column $k$ and $J_k$ the other columns in row $k$. The
symbolic Schur update can create entries only in $I_k\times J_k$,

$$
G'_{ij} = G_{ij}-G_{ik}G_{kj}/G_{kk}.
$$

Count the missing entries of that rectangle exactly. Select the pivot
with the smallest count, breaking ties by rectangle size, total incident
edges and physical row index. Insert its rectangle and remove its row
and column. A single integer represents the surviving column set of a
row. This uses only the fixed structure and runs once per specialization.
It is a greedy local decision without a global minimum guarantee.

### Scope of the change

Apply the same permutation to rows and columns, preserving the shifted
diagonal. Pass the relabelled pattern through modax's natural-order
symbolic analysis and restore its permutation metadata. This keeps
the stock physical-index map, compressed Jacobian writer, sparse LU
factorization and two triangular substitutions. It applies only to the
tagged ABCMB interval callback in an isolated build. Values never choose
a pivot at run time. The full step and all physical sensitivity solves
share the layout.

| Phase | Unknowns | LU entries, AMD / directed | Factor updates | Products per substitution pair |
| --- | ---: | ---: | ---: | ---: |
| Early | 100 | 491 / 450 | 937 / 613 | 391 / 350 |
| Fluid | 34 | 177 / 159 | 263 / 161 | 143 / 125 |
| Streaming | 7 | 38 / 34 | 44 / 33 | 31 / 27 |

A single-direction thread uses one factorization, eight primal and
eight tangent substitutions per attempt. Counting lower multiplier
products, Schur updates and off-diagonal substitutions gives 7,401
versus 6,393 products in the early phase. This excludes diagonal
scaling, rate evaluation, differentiation, stage combinations, memory
traffic and step control. Offline compilation for SM75 with the shared
[stage fields](STAGE-FIELDS.md) changes the static instruction count
from 19,184 to 18,560 and local loads plus stores from 6,823 to 6,534.
Registers remain at 255 per thread. These counts describe generated
code, without giving a measured accelerator runtime.

## Sensitivity to rounding

The absence of data-dependent pivoting makes numerical checks important.
The different arithmetic order changed work counters for 11 of 400
wave trajectories at the two FP64 physical inputs. All completed the
same 500 requested samples. Trial counts were 207,993 with AMD and
208,001 with the directed order. Across the 5 million primal history
entries the relative L2 difference was $8.82\times10^{-9}$. The
largest difference over four directional histories was
$6.04\times10^{-7}$ or less.

A common full FP64 projector gave a largest absolute TT bandpower
change of $8.63\times10^{-10}$ square microkelvin. The maximum
absolute log likelihood change was below $2.31\times10^{-10}$,
including original SimAll. Relative L2 change in the scaled smooth
cosmology force was below $1.65\times10^{-11}$. Replaying the four
saved rows with Cobaya's clipy interface on CPU agreed within
$2.51\times10^{-12}$ per component. These two inputs do not bound
roundoff under FP32 or for other models. The default stays AMD.

## Reproduce

Use the inputs and environment from [the stage study](STAGE-FIELDS.md).
Repeat the following command without `--directed` in a separate fresh
directory to obtain the control. The source package remains unchanged.

```bash
python -m modax_pe.step_limit selected --step .03 --affine --coupled --stage-fields --selected-saves --directed
PYTHONPATH="$PWD/selected:$PYTHONPATH" JAX_ENABLE_X64=true JAX_PLATFORMS=cpu \
  python -m modax_pe.trial_history dual.npz actual --axis log --original-quotients
PYTHONPATH="$PWD/selected:$PYTHONPATH" MODAX_TARGET=cuda \
  python -m modax_pe.interval_code coupled binary.json
```

For an opt-in sampler build see [STREAM.md](STREAM.md). Use the same
configuration for forward calls and reverse diagnostics. Random
nonsymmetric tests also reconstruct the factors independently,
recover all physical indices and check five right-hand sides.
