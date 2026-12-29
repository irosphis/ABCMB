# Use a physical gradient only where the momentum changes

[Integrator](split_hmc.py) · [Physical model](split_model.py) ·
[Driver](run_split.py) · [Regression tests](test_split_hmc.py) ·
[Full direct comparison](STREAM.md) · [Independent chain groups](CHAIN-GROUPS.md)

## Where the derivative work goes

In velocity Verlet an orbit with $L$ drifts, initialized with the force
from the last retained position, needs $L$ fresh gradients. One of
these is at the new endpoint. On a T4 a [full, eight-position
evaluation](BATCHES.md) costs substantially more with four modax/Enzyme
directions and six projected columns than without them. For the
acceptance probability alone, both endpoint *values* suffice.

Here the expensive derivative calls occur at intermediate positions of
a symmetric split integrator. Each of them uses the actual ABCMB
hierarchy and a fresh background. Only those calls use single-precision
integration and mixed optics. A separate FP64 calculation at the
proposed position returns just the lensed spectrum, Plik, Commander,
the unmodified SimAll lookup, prior and parameter Jacobian. A rejection
retains the previous exact endpoint evaluation. The word exact here
refers to the specified discretized FP64 numerical target.

This is an application of [split Hamiltonian Monte Carlo](https://arxiv.org/abs/1106.5941)
with a Gaussian part whose flow is analytic. Approximate nonconservative
kicks additionally require the explicit reversibility and volume
argument below.

The optional delayed thermal derivative and the checked zero-direction
elision are described in [the optical-depth analysis](OPTICAL-DEPTH.md).
The [radiation coordinate](RADIATION.md) is an opt-in change to the
dynamics used for the kicks. The independent CUDA endpoint uses
the original log scale factor, physical background, full radial
formula and full-angle lensing calculation. Neither the trial
clock nor a secant of the lowE table enters its acceptance score.

## Coordinates and map

Use the [fixed metric](STREAM.md) with the pilot covariance and curvature
cap. Here the initial curvature estimate uses the proposed force model.
Freeze all choices before any momenta are drawn. In chain $i$ write
$q=q_i+Bz$, where $q$ is the transformed physical coordinate. Let
$\bar q$ be the common pilot mean over 376 positions (368 with 16 chains) and
$m_i=B^{-1}(\bar q-q_i)$, so $u=z-m_i$ is centered on that mean.
Define the numerical target in these coordinates by $\pi(z)$, including
the nonconstant Jacobian of the physical transformation. Momentum is
standard Gaussian.

Split the Hamiltonian into

$$
 H_0=\tfrac12\lVert u\rVert^2+\tfrac12\lVert p\rVert^2,\qquad
 H_1=-\log\pi(z)-\tfrac12\lVert u\rVert^2.
$$

Use $R_a$ for the exact $H_0$ flow and $K_b$ for a kick from an
approximation $g(z)$ to the full score in whitened coordinates,

$$
 R_a(u,p)=(u\cos a+p\sin a,p\cos a-u\sin a),
 \qquad K_b(u,p)=(u,p+b[g(m_i+u)+u]).
$$

One step consists of $R_{h/2}$, $K_h$ and $R_{h/2}$. The plus sign on
$u$ cancels the Gaussian force already included in the rotation.
For a unit Gaussian and its exact score the kick vanishes. At total
angle $\pi/2$ the proposed displacement from the center is the initial
momentum. In general this property does not hold. An orbit uses a
fixed number of kicks and ends with an independent value calculation.

Each rotation is orthogonal with determinant one. A kick translates
momentum for each fixed position, preserving joint volume even for a
discontinuous position-only guide. Momentum reversal conjugates each
submap to its inverse. The symmetric product is therefore reversible,
and the orbit followed by momentum reversal is an involution in exact
arithmetic. These two facts allow the usual Metropolis acceptance rule

$$
 \log r = \log\pi(z') - \log\pi(z) +
             \tfrac12(\lVert p\rVert^2-\lVert p'\rVert^2).
$$

No intermediate value appears in this ratio. The optional one-bin EE
secant is also confined to the kicks. Each chain must see a deterministic
force of its own position. In particular a batch must never set the
physical integration tolerance or the radial reference from its current
moving rows. All stored terminal gradient slots are zeros and are
ignored by this integrator. The full physical endpoint remains in the
carry. The implementation uses the same BlackJAX momentum refresh,
static binomial selection and nested JAX scan as the other direct runs.

## A scalar optical force inside the orbit

With `--projection shared --adjoint-sky`, the metric construction
still records all six spectral columns at each initial position.
Each subsequent physical kick uses [one optical cotangent](../projection/ADJOINT.md)
and four forward evolution directions. The lowE secant, if selected,
enters that same contraction. Write the physical-coordinate map as
$x=h(z)$, including whitening. The kick needs

$$
  g_z=Dh(z)^T g_x+\nabla_z\log|\det Dh(z)|.
$$

The implementation pulls back the physical force and a unit cotangent
on the log Jacobian through the coordinate map only. It never applies
reverse mode to the adaptive ODE. The host callback receives only the
six cosmological inputs. Foregrounds and calibration enter the
cotangent at the actual full position. The optional route records the
whitened discrepancy against the pilot columns for every chain.

A CPU regression of the eight-chain block writer with a step in the
test density produced 150 acceptances in 192 trials on both routes,
with identical decisions. The largest relative discrepancy in the
initial whitened force was $3.10\times10^{-14}$. This exercises the
coordinates, split, orbit and acceptance machinery on an analytic
target. It is separate from the physical throughput measurement.

## Where the two implementations meet

modax 0.9.0 selects one floating-point policy per process, including
Numba's scalar typing. The independent warp CUDA kernel compiled by the
ABCMB implementation uses FP64 even in a modax FP32 process. This lets
the trajectory and the acceptance calculation coexist without changing
a global numeric policy between steps or transferring spectra through a
host process. Both call the same CPU HyRex model, the uniform-grid rate
evaluation and the same 200-mode ABCMB hierarchy with 500 output times.
The endpoint uses the ordinary aligned CUDA Rodas5P with descending
modes, register factors and full FP64 moving optics. The default
`--endpoint-sky native` retains both original radial formulas. The
`linear` alternative factors the sources and lens interpolation. The
`paired` alternative also uses [two FP64 tail polynomials](../projection/DEBYE.md).
Choose one projection before initialization and keep it fixed for
both sides of every acceptance test. A polynomial changes the
numerical target even when its error is very small. The log records
the endpoint and proposal optics separately.

With `--late-tau --force-cells 4` the physical force uses
[parallel increments](CELL-INTEGRALS.md) for conformal time and
optical depth. Acceptance retains the original background integrators.
Each kick and each endpoint evaluation still needs its own fresh
background at its own physical parameters.

An optional [CPU schedule](SAHA.md) evaluates independent post-Saha
corrections in small panels within the proposal. The acceptance
branch retains the original HyRex loops.

The force can use the original moving-grid mixed optics, the [factored
source and lens operators](../projection/CHANNELS.md), or the
[shared, partitioned radial projection](SKY.md). The latter changes
numerical quadrature and has a finite range of distance stretches. A
nonfinite evaluation aborts a block, including failed intermediate
forces. This avoids treating a numerical failure as a region of zero
posterior probability.

With $n$ kicks per proposal the new timing model is $n G + V$, with
$G$ the cost of the physical proposal force and $V$ the FP64 endpoint
value. Compare this to $L F$ for $L$ direct FP64 Verlet gradients.
These are independent of any change in mixing. A lower time per proposal
is useful only when compared alongside acceptance, autocorrelations,
ESS per elapsed second, reverse-orbit accuracy and posterior agreement.

## Verification

The CPU tests use an offset force with a nonsymmetric Jacobian and a
piecewise Gaussian target. They check absolute determinant, reversal
and the discrete target probability, including an intentionally wrong
intermediate log density. A separate CPU algebra test of the real
checkpoint writer, blackjax selection, coordinate map and NumPy
replay covered 192 decisions and reversed 48 paths, including 18
rejections. Maximum reconstructed log-ratio error was below
$4\times10^{-14}$. These are implementation checks, not Planck samples.

The [replay](replay_direct.py) reconstructs every rotation and kick
independently using NumPy, merging adjacent half rotations. It regenerates
the momentum and acceptance keys, checks both endpoint terms and
compares the retained position after each transition. The last block
also reruns every unfiltered endpoint with reversed momentum using the
same compiled physical solver. This matters in FP32, where a tiny change
in position could change an adaptive trajectory or a lookup bin.

## Example

Follow the environment, data and telemetry setup in [STREAM.md](STREAM.md).
The count following the steps flag denotes physical kicks. There is
one additional value-only solve per proposal. The first orbit in every
block retains all spectra including the endpoint. The complete block
retains all positions, forces, components and decisions.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" stream "$WORK/positions.npz" \
    --split --chains 8 --projection linear --steps 2 --dt .58 --block 8 --blocks 4
python -m modax_pe.stream_analysis out analysis "$CONTROL/modax" "$CONTROL/class"
```
