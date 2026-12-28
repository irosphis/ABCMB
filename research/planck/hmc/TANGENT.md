# Direct endpoint HMC with fixed ABCMB spectral derivatives

[Driver](run_tangent.py) · [Proposal](tangent.py) · [Direct solve](endpoint.py) · [Low-ell force](lowe_force.py) · [Analytic test](check_tangent.py) · [Amplitude coordinates](AMPLITUDE.md)

The cost of a standard trajectory is roughly proportional to the number
of new spectrum calculations with derivatives. Here the physical solver
supplies the derivatives once, before the run. All kicks use the same
fixed expansion and the full nuisance model. Every proposed final
position receives a fresh, moving-grid, lensed Boltzmann solution.
The chain caches the true log density for the state it retained. One
transition therefore needs one new forward solve per chain.

The full differentiated trajectory driver remains available in
[run_forces.py](run_forces.py). Its timings and its step counts have
a different interpretation.

## Two distinct functions

Let $x$ be the 27 physical coordinates and $z$ the unconstrained
coordinates. [The transform](dynamics.py) applies a fixed matrix $R$
followed by logit or affine maps. Its log Jacobian $J$ omits
$\log|\det R|$, a constant for the run. The accepted density is

$$
L(z)=\log\mathcal L_{\rm Plik}(x,C(x))
+\log\mathcal L_{\rm Commander}(x,C(x))
+\log\mathcal L_{\rm SimAll}(x,C(x))+\log\pi(x)+J(z).
$$

Here $C$ is evaluated with the direct ABCMB forward solver. All
three components reuse it. The shared calibration and SZ constraint
enter the physical prior only once. The spectra are lensed. Additional
reconstruction data are disabled.

For the momentum update only, set $u_i=(x_i-x_{0i})/s_i$ for the six
cosmological parameters. ABCMB gives the scaled spectral derivatives
$B_i=s_i\,\partial C/\partial x_i$ at a specified reference point.
The driver also supports symmetric differences of the derivatives
at $u=\pm r e_j$ with explicit symmetrization in the two indices.

$$
H_{ij}=\frac{B_i(r e_j)-B_i(-r e_j)+
B_j(r e_i)-B_j(-r e_i)}{4r},\qquad
\widetilde C=C_0+\sum_i B_i u_i+\tfrac12\sum_{ij}H_{ij}u_i u_j.
$$

Order one omits the second derivative term. The order two implementation
uses seven initial paired derivative solves, including a duplicate center
in the first pair for shape reuse. It freezes the coefficients and the
metric before generating any momentum. Adaptive steps and discrete
approximation switches in the ODE make these derivatives imperfect.
The expansion is never substituted for an endpoint spectrum.

For lowE let $v_\ell=D_\ell^{EE}/(A_{\rm Planck}^2\,\Delta)$ be
the continuous bin coordinate and $T_\ell$ the log-likelihood table.
In the original SimAll likelihood the contribution is
$T_\ell[\lfloor v_\ell\rfloor]$. At noninteger $v_\ell$ the derivative
of its average over a symmetric interval of half-width one is

$$
g_\ell(v_\ell)=\tfrac12\left(
T_\ell[\lfloor v_\ell\rfloor+1]-T_\ell[\lfloor v_\ell\rfloor-1]\right).
$$

The proposal clamps table indices at the edges. It includes the
calibration derivative $-2v_\ell/A_{\rm Planck}$. This secant and a
positive estimate of local curvature help the proposal explore the
optical-depth direction. The score at both endpoints always uses the
original discontinuous table. The driver reports any nonfinite kick
replaced by a zero shear. An invalid physical solve aborts the run
with the offending chain, mode and proposal.

## Why the correction works

Generate $p$ from a standard multivariate normal. One leapfrog step
is $K_{h/2}D_hK_{h/2}$, with $K_a(z,p)=(z,p+aF(z))$ and
$D_a(z,p)=(z+ap,p)$. Each map is a translation in one variable at
fixed value of the other and preserves Lebesgue measure even for a
discontinuous deterministic force. Momentum reversal conjugates each
map to its inverse. The symmetric sequence repeated a fixed number of
times and followed by momentum reversal is a volume-preserving
involution. Consequently the correct log acceptance ratio is

$$
\Delta=L(z')-L(z)+\tfrac12(\Vert p\Vert^2-\Vert p'\Vert^2).
$$

[BlackJAX](dynamics.py) supplies the kick, integrator, and independent
Metropolis draws. The trajectory runs inside a JIT-compiled scan.
The exact endpoint is outside this scan and includes CPU background
work. The score in the proposal integrator state is explicitly replaced
before the decision. The force stored after a rejection or acceptance
always corresponds to that position in the same fixed proposal field.

The argument assumes a deterministic geometry, independent momenta,
and mutually consistent state and density values. It establishes
invariance for the numerical ABCMB target. It cannot establish
agreement with a more accurate Boltzmann solution, mixing, or a
valid dynamic stopping rule for NUTS.

## Reproduction

Use the [T4 setup](operator/device/README.md) from research/planck.

~~~sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
JAX_PLATFORMS=cpu python hmc/check_tangent.py
JAX_PLATFORMS=cuda,cpu python hmc/run_tangent.py \
  --data "$PLANCK_DATA" --out chain --chains 4 --rounds 2048 --block 16 \
  --steps 5 --dt .285 --ridge .005 --order 2 --radius 1 --seed 218457 \
  --rate 512 --audit 10 --audit-every 64
~~~

The [known-distribution test](tangent-check.json) has six Gaussian
coordinates with a weight of four on the positive first half-space.
Its deliberately incorrect force uses a curved coordinate and a
spurious proposal energy. The expected positive probability is 0.8.
The measured probability was 0.79976 over eight chains of 10,240 kept
positions. The maximum position or momentum reversal error was
$8.89\times10^{-16}$.

A block holds consecutive draws, repeated positions for rejected moves,
the initial and final momenta, candidate coordinates, score components,
keys, log acceptance ratios, solver counters and synchronized stage
times. The checkpoint also retains the current force and the PRNG key.
Use the same options with --resume to continue a completed block,
or --anchor-from pointing to a pilot directory to reuse only its
checksummed proposal expansion. In the latter case the sampler still
solves the initial spectra and starts with a fresh state.
