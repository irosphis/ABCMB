# What accounts for the difference in perturbation runtime?

We recorded the work done by both integrators in a single Tesla T4 session.
This experiment isolates two effects, arithmetic precision and the number of
attempted steps. A comparison with ABCMB equations on both back ends still
requires a separate physical implementation.

| Two input cosmologies | Modes | Accepted + rejected | Rejected | Warm median, ms |
|---|---:|---:|---:|---:|
| DISCO-EB, CMB weights, single | 164 | 41,340 | 1,969 | 50.71 |
| DISCO-EB, no CMB overrides, single | 164 | 30,903 | 1,286 | 68.02 |
| DISCO-EB, CMB weights, single | 200 | 59,300 | 3,060 | 74.38 |
| DISCO-EB, CMB weights, double diagnostic | 200 | 58,870 | 2,989 | 204.37 |
| ABCMB, cooperative Rodas5P, ordinary ceiling | 200 | 208,999 | 11,903 | 455.60 |
| ABCMB, cooperative Rodas5P, early phase ceiling | 200 | 175,550 | 13,342 | 379.56 |

Each 200-mode run uses the same ordered wave numbers, up to 4.3413/Mpc.
The source layouts, background computation, tolerance policies and closures
differ. DISCO integrates five background and 98 perturbation states, returns
four perturbation sources and broadcasts three background observables at
600 times. It uses explicit reionization redshifts, the LCDM_MNU model with
RSA enabled and the package CMB weights. ABCMB integrates 103 states and
retains 25 fields at 500 times given an already computed background. All
times stop before the angular projection or likelihood. The CUDA measurements
use precompiled kernels and synchronized outputs. The DISCO times use
synchronized JAX calls with prepared parameters. First grid preparation took
201.14 s, including a solve. The double diagnostic reused that grid in a
fresh process and took 213.61 s for the first call.

On the common wave grid, the last row costs 5.10 times the single-precision
DISCO measurement. It executes 2.96 times the trials. The remaining factor
is 1.72 in time per aggregate trial. Switching the diagnostic to double
increases DISCO time by 2.75 with a 0.7% change in trial count. Against
that control the corresponding factors are 1.86, 2.98 and 0.62. These
ratios are descriptive. Threads in a warp can take very different numbers
of steps. Removing the CMB weight overrides even *reduces* total attempts
while raising wall time. Aggregate trials cannot predict throughput alone.

The largest absolute difference in work comes from 0.01 < k <= 0.5/Mpc.
In that range the early-phase ABCMB kernel takes 111,604 trials and DISCO
takes 34,411. The 10,282 rejected trials in excess across all modes would
explain very little of the total gap. For the exact counts see the JSON
reports below.

## Controls and reproduction

Run the DISCO programs in the environment pinned by `reference.txt`,
separately from ABCMB. Set `JAX_ENABLE_X64=True` for preprocessing.
`inputs.npz` is the common physics fixture from `forward/common.py`,
and `waves.npy` holds the ABCMB wave grid.

```sh
python trial_counts.py inputs.npz out/disco --modes waves.npy --unweighted
python control_precision.py inputs.npz out/double --modes waves.npy
python count_work.py out/abcmb out/disco --out count-single.json
python count_work.py out/abcmb out/double --out count-double.json
```

The raw work-count archive contains both sets of accepted and rejected
counters, configuration records, environment locks and timed calls. The
ABCMB controls are `scalar-control.npz` and `primal-fast-base.npz`. The
two JSON reports are [single](count-single.json) and [double](count-double.json).
The default instrumented reference matches all seven public `solve_eb`
outputs exactly on the two 164-mode rows. The separate double run overrides
the package's modax precision selection. Its largest per-source relative
difference from the public call is 3.12e-5 in L2. Treat that experiment as
a timing diagnostic. It does not establish parity of the physical solutions.

In modax 0.9.0, `by_forward_mode` handles a different bottleneck. It seeds
physical parameters in a reverse-mode request and shares seeds among
independent rows. The 6.4 to 0.68 s example in `modax/_solve.py` compares
this with raw-input columns on two DISCO cosmologies and four parameters.
The authors explicitly document that the wrapper leaves forward mode
unchanged. Our CUDA control already propagates four physical directions.
An ABCMB comparison must therefore time the same columns and check the
derivatives of moving switches and output times.
