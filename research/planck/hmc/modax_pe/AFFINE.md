# A sparse state matrix and one shared Rodas5P stage body

[Selected dense output](SAVES.md) · [Reuse the early matrix response](COUPLING.md) · [Coefficient generator](affine.py) · [Stage loop](rolled.py) ·
[Isolated build](step_limit.py) · [Numeric record](matrix-host.json) ·
[GPU study driver](run_pipeline.py)

These are opt-in research variants for modax-solvers 0.9.0. They leave
the installed distribution, ABCMB defaults and independent CUDA endpoint
untouched. The baseline in each comparison uses the same 0.03 step
ceiling in $\ln a$ and the same physical approximation switches.

## What is linear

Hold fixed a Fourier mode, time $t$, parameters $p$, interpolated upstream
values $u$ and regime $q$. The active ABCMB perturbations obey

$$
y'=F_q(y,t,p,u)=A_q(t,p,u)y+b_q(t,p,u).
$$

A stationary moment can still contribute through its value at the
entrance to a regime. In the reduced system these values travel as
parameters. They can produce a nonzero $b_q$. The state derivative is
$A_q$, but a physical direction $s$ obeys

$$
s'=A_q s + (D A_q)y + D b_q.
$$

Here $D$ differentiates the coefficients along the input direction,
including the upstream and carried entry values. An algorithm that used
only $A_q s$ would lose physical sensitivity.

**State matrix.** The original sparse implementation colours the columns
and seeds batched Enzyme sweeps. For example, the compact early system
has 100 active rows, 346 structural entries and 18 colours. At build
time the optional generator propagates sparse expression coefficients
through the actual specialized scalar RHS. It validates the identity
map for the active variables, rejects nonlinear state operations or
state-dependent gates and checks every index against the modax sparse
pattern. It writes $-A_q$ to the existing packed LU slots. modax still
clears fill-in and applies the diagonal shift. Enzyme supplies the
explicit time derivative and the full sensitivity equations, including
the parameter derivative of the step matrix. UFA and RSA events,
moving history times, tolerances and the error controller are unchanged.

**Stage body.** Eight unrolled stage solves generate a large kernel.
The stock loop mode shares the RHS call but dispatches to eight
specialized combinations. In the new buffered path one loop reads
the original lower-triangular $a_{ij},c_{ij}$ and $d_i$ from constant
memory. For each stage it builds the state, evaluates the rate,
accumulates the time and previous-stage terms and calls a single shared
linear solve site. In the increment convention of the installed code,

$$
\left[(\gamma h)^{-1}I-A_q\right]k_i =
F_q(Y_i,t+\alpha_i h)+h d_i\partial_t F_q+
h^{-1}\sum_{j<i} c_{ij} k_j .
$$

The final two corrections update $Y_i$ incrementally. The LU factor,
triangular solves and coupling to each tangent still come from modax.
Only the buffered sensitivity path is eligible. A request for second
parameter derivatives, a transformed clock or an untagged callback
retains the corresponding library stage implementation.

## CPU physical replay

Two backgrounds, 200 modes per background, four dynamical tangents,
500 output times, 25 fields, FP64. All three variants returned all
outputs. Relative to coloured differentiation the direct matrix changed
adaptive counters for 14 of 400 trajectories. Relative L2 changes were
$7.00\,10^{-9}$ for the values and at most $8.03\,10^{-7}$ for the
four history derivatives. Across the two full primary Planck scores,
the largest absolute log likelihood change was $1.56\,10^{-10}$ or
less, with zero SimAll changes. The scaled smooth-force norm difference
was $4.98\,10^{-12}$ relative to the control. The independent process
running Cobaya with NumPy clipy replayed the four saved inputs within
$2.51\,10^{-12}$ per component. Both likelihood paths use clipy.

The direct matrix with stock stage loop and with the new shared loop
produced identical 25,000,000 history entries, status arrays and
per-phase work. This comparison covers CPU FP64 at two points only.

## Offline T4 compilation

The early FP32 interval, one direction per thread, SM75. Counts include
the whole CUDA kernel, not just a solve. The reference and direct rows
are unrolled. The other two rows use the direct matrix with respectively
the modax stage selector and the new shared body. The compilation
measurements are single wall-clock observations with concurrent CPU work.

| Build | Static instructions | Local loads and stores | Stack B/thread | Registers/thread | Compile s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coloured | 66,976 | 27,256 | 21,216 | 255 | 192.2 |
| Direct | 66,832 | 27,176 | 21,104 | 255 | 207.2 |
| Stage selector | 58,080 | 26,806 | 25,984 | 255 | 362.9 |
| Shared body | 19,008 | 6,607 | 16,880 | 255 | 50.3 |

Replacing colouring alone barely changes this binary. Sharing the solve
substantially reduces instruction footprint. A loop can execute a static
load many times. These numbers give neither dynamic memory transactions
nor an execution speedup. Judge sustained throughput on physical GPU runs.

## Reproduction

Use the [pinned environment and physical inputs](README.md). Keep each
build in a clean private directory. CPU replay of the baseline uses
the original quotients and the stock explicit stage loop, as in the
[early-system comparison](EARLY.md).

```bash
export PYTHONPATH="$HMC:$HMC/..:$HMC/../../.."
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu
export XLA_FLAGS=--xla_cpu_enable_fast_math=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMBA_NUM_THREADS=2 NUMBA_THREADING_LAYER=workqueue
python -m modax_pe.step_limit base
python -m modax_pe.step_limit matrix --affine
python -m modax_pe.step_limit stage --affine --rolled
for build in base matrix stage; do
    MODAX_TARGET=cpu PYTHONPATH="$PWD/$build:$PYTHONPATH" \
        python -m modax_pe.trial_history dual.npz "$build" --axis log --original-quotients
done
```

For offline inspection use a CUDA 13 compiler and put `nvdisasm` and
`cuobjdump` on PATH. The measurements used version 13.5.76 of the two
inspection utilities. Each command targets SM75 without running a GPU.

```bash
for item in base/coloured matrix/direct matrix/selector stage/rolled; do
    build=$(dirname "$item")
    mode=$(basename "$item")
    MODAX_TARGET=cuda PYTHONPATH="$PWD/$build:$PYTHONPATH" \
        python -m modax_pe.interval_code "$mode" "$mode.json"
done
```

For a paired T4 experiment the last positional argument `rolled` adds
a three-way joint comparison after the main passes. Each of the six
eight-position batches uses identical host inputs for all three runs.
The six permutations balance the launch order. The controls are coloured
and direct (both unrolled), followed in the report by direct with the
shared body. The main run uses the direct matrix. Use `affine` instead
for only the first two arms. Leave the argument out for the stock path.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline \
    "$WORK/positions.npz" 4 0 6 single off off off off off bessel bounded off off rolled
python -m modax_pe.compare_pipeline out "$BASE/out" comparison.json --modes single
```

For the stream driver, `--affine` and `--rolled` are independent optional
prefixes directly after the positions file (after `--split` if present),
in that order. Keep compiled kernels from different builds isolated.
Actual sampling still evaluates a full target at the endpoints. Speed
and gradient accuracy must be considered separately.
