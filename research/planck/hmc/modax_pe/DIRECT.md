# Direct Planck trajectories through a JAX scan

[run_direct.py](run_direct.py) uses the original two physical rows from
[points.json](../stage/points.json). It evaluates the lensed TT, EE,
BB and TE spectra with the chosen ABCMB backend at every drift. A
separate test in [run_tangent.py](../run_tangent.py) uses a local
expansion only for the proposal and a direct solution for each
Metropolis endpoint. Timings of these two experiments measure different
quantities.

An [optional comparison](INTERIOR.md) tests a SimAll proposal force,
a modax interior with FP64 CUDA endpoints and numerical reversibility.
It runs fresh direct solutions in the backward direction.

A [separate batch experiment](WIDE.md) can follow both trajectories
to measure the effect of simultaneous physical inputs at larger
batch sizes. The two-chain transition kernel stays unchanged.

## Computation

The leading dimension holds distinct, conditionally independent
cosmologies. The following operations run for a batch at the current
physical positions.

1. The native ABCMB background and HyRex execute on CPU with the four
   physical JVPs. [bridge.py](bridge.py) uses a pure JAX callback to
   collect the array leaves into one buffer per dtype. It reconstructs
   the PyTree on the device. The preparatory call fixes metadata,
   shapes and dtypes. No values from that call enter later solves.
2. A cooperative CUDA implementation or the compact modax/Enzyme
   implementation evolves all 200 wavenumbers per cosmology. Both
   use the original switch definitions and a 0.03 maximum step in
   log scale factor. A mode must fill all 500 requested time slots.
3. The common projector adds the primordial amplitude and tilt
   directions to the four evolution directions. It returns $C_b$
   and the six physical columns $J_b$ for row $b$. The physical
   spectrum Jacobian is block diagonal across cosmologies. Its
   custom JVP is $dC_b=J_b\,dx_b$. The derivative rule does not
   differentiate through a host callback, a table of fitted spectra
   or a trajectory history. It uses the columns computed at that point.
   Higher derivatives through the callback are unsupported.
4. The default wraps this JVP with
   `modax.by_forward_mode(independent_rows=True)`. The comparison
   uses the transpose of the same six-column JVP directly. Both
   paths already have physical directions. Their ratio cannot be
   compared to a speedup from replacing a unit seed for every entry
   of a long output vector. A shared fitted hyperparameter that
   couples rows would invalidate the independent-row assumption.
5. The differentiable Planck score and the position transform supply
   the remaining derivatives, including the foreground and calibration
   parameters. The outer computation uses `jax.value_and_grad` and
   two nested `jax.lax.scan` loops. This is a compiled chain with
   an explicit host dependency. Each drift waits for its CPU result.

## Proposal and correction

For each row the sampled coordinate $z$ maps to $q=q_0+Rz$ and then
to physical parameters $x=f(q)$. The shift $q_0$ is fixed from the
row's starting point. The two backends share a constant symmetric
matrix $R$ estimated from the initial CUDA Jacobian. Its determinant
cancels between endpoints. The nonlinear log Jacobian
$L=\log |\det f'(q)|$ is evaluated on every call.

Let $S$ denote Plik TTTEEE, Commander TT and the log prior, and $E$
the original discrete SimAll EE log likelihood, including calibration.
The force in [direct_hmc.py](direct_hmc.py) is

$$
F(z) = R^T \left[f'(q)^T (S_x+J^T S_C)+\nabla_q L\right].
$$

Here $J$ has zero columns for nuisance parameters. BlackJAX's velocity
Verlet kicks use $F$ alone. With fresh unit Gaussian momenta $p$, the
log ratio before clipping is

$$
\Delta = [S+E+L]_{\rm end} - [S+E+L]_{\rm start}
        + (\|p_{\rm start}\|^2-\|p_{\rm end}\|^2)/2 .
$$

The individual kicks and drifts are translations at fixed position
and momentum respectively. Their Jacobian determinants are one wherever
defined. The symmetric sequence followed by a momentum reversal is
an involution for a deterministic force. The usual Metropolis test with
$\min(1,\exp\Delta)$ therefore corrects omission of $E$ in the force
and errors of a deterministic proposal force. It cannot correct errors
in the numerical spectra used for the endpoint score. This argument
makes no smoothness assumption on SimAll. It does not justify using
an arbitrary modified force with NUTS.

## An exactly integrable control

[The CPU control](check_jump.py) uses the same compiled block, the
independent-row spectrum transformation and six normal coordinates.
It replaces the likelihood by a standard normal density multiplied by
$h$ when $x_1\ge0$. The force is always $-x$. The jump is evaluated
only in the true score. For $h=4$ the exact positive mass is
$h/(1+h)=0.8$, the mean is $\sqrt{2/\pi}(h-1)/(h+1)$ and the second
moment is one.

[Four chains](jump-control.json) of 8,192 retained transitions after
512 discarded transitions each gave positive mass $0.80334\pm0.00373$,
mean $0.48524\pm0.00800$ and second moment $1.00695\pm0.01069$.
Errors are estimated from non-overlapping blocks of 128 draws.
Removing the jump from the target while keeping the same force and
seed yielded $0.50571\pm0.00332$ for the positive mass. This checks
the transition with a known discontinuity. It cannot certify the
physical score or the number of Planck samples needed for inference.

```bash
JAX_PLATFORMS=cpu MODAX_TARGET=cpu JAX_ENABLE_X64=true python -m modax_pe.check_jump analytic.json
```

## Run and replay

Follow [the environment and data instructions](README.md) through
setting WORK, DATA, HMC, CUDA paths and the Python environment. Use
a fresh working directory with the upstream subtree prepared as in
those instructions. The example runs two chains, three drifts per
transition and four blocks of four transitions. The last arguments
specify the number of sensitivity directions per thread (1, 2 or 4)
and the late state layout (full or drop). Only modax uses those
arguments. Run the width comparison before selecting its fastest
correct layout.

```bash
cd "$WORK"
(
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,clocks.mem \
        --format=csv -lms 250 > gpu_samples.csv &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" direct 4 full > run.log 2>&1
)
cp gpu_samples.csv out/
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
for variant in scancuda scanmodax; do
    python -m modax_pe.replay_direct out/$variant out/gpu_samples.csv "$variant.json"
done
```

In a separate Cobaya environment with clipy's JAX path disabled, rescore
the physical trials, including rejected proposals.

```bash
CLIPY_NOJAX=1 python "$HMC/reference/verify_saved.py" "$DATA" cobaya.json \
    out/scan*/{baseline,initial,block_*}.npz
```

Each block retains the positions, forces, actual spectra, raw components,
proposal momenta and RNG keys needed for the independent CPU replay.
The saved coordinates named trial index every drift. The array named
x contains the retained physical positions. The replay reconstructs
the integrator, checks the decisions and evaluates a counterfactual
with the same uniforms but no lowE correction. This counts changed
decisions at the actual proposals, without generating an alternate
chain. It separates the RMS smooth log ratio from the RMS change
of raw SimAll, checks both directions of the decision change and
matches the checkpoint force to the final retained state, including
when the last proposal was rejected. The reported mean squared jump
uses all sampled coordinates in z and counts rejections as zero.
The verifier does not differentiate the cosmology again.

One round advances both chains once. It reuses the previous endpoint
force and performs three new batched direct evaluations for the settings
above. The warm median omits the first block and excludes disk writes.
The summary separates staging, lowering, compilation and execution.
Board samples at 250 ms intervals can miss short peaks. JAX peaks are
process high-water marks. Non-finite results or a failed mode invalidate
the block. A short successful run establishes execution and replay
only. Use long, diagnosed chains to report posterior constraints.
