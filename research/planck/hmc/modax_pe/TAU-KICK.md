# Physical proposals with one optical-depth tangent

[Full nine-coordinate orbit](CORE.md) · [Thermal calculation](thermal.py) ·
[Host results](tau-host.json) · [Orbit tests](test_tau_kick.py) · [Driver](physical_run.py)

## What can be omitted

The [core orbit](CORE.md) uses a lower triangular metric in the
coordinates ordered by physical dependence. For this model, split the
whitened coordinates $z$ as follows.

| Indices, zero based | Corresponding block | Dynamics in this experiment |
| --- | --- | --- |
| 0–2 | Baryon density, cold matter density and h | Gaussian rotation |
| 3 | Optical depth | Rotation and a physical residual kick |
| 4–5 | Log amplitude and tilt | Rotation and a primordial residual kick |
| 6–8 | Three calibrations | Rotation and a residual kick |
| 9–26 | Foreground residuals | Separate conditional update |

These statements concern whitened variables. The triangular map
couples a change of the first three to the later physical parameters.
All 27 physical parameters enter the endpoint density.

Write $x=D(q_0+Lz)$, where $D$ includes the amplitude shear, and let
$J=\partial x/\partial z$. The first three physical coordinates
depend only on the first three $z$ entries. The amplitude shear
maps optical depth to amplitude, never in the opposite direction.
For $i\geq 3$ the spectral part of the pullback is therefore

$$
 \sum_{j=3}^{5} J_{ji}
 \left(\frac{\partial C}{\partial x_j}\right)^T\partial_C \ell.
$$

The physical spectrum depends on the first six parameters only.
We still include the direct parameter gradient and the gradient
of the log Jacobian. The three required spectral columns are
optical depth, log amplitude and tilt. Only optical depth enters
the evolution equations. No linearization of a spectrum is used
to obtain its value.

## The change to the Hamiltonian map

Define $P$ to retain coordinates 3 through 8. Use the same
analytic rotation $R$ on the first nine coordinates as before.
The kick now reads

$$
 p \longleftarrow p+\epsilon P\{g(z)+z-m\}.
$$

The first three components of the stored effective score are
$m_i-z_i$, giving identically zero residual. This deliberately
changes the proposal. At the two-kick baseline's recorded positions,
the omitted residuals contributed 0.19246 of the 0.75876 total
mean squared residual norm in the first nine coordinates. The
relative cost and the acceptance penalty must be measured together.

For fixed position the kick translates only six momenta. Translation
preserves volume. Momentum reversal takes the step to its inverse.
Composing half rotations symmetrically around that kick gives a
reversible volume-preserving proposal, with the usual momentum flip.
All endpoint likelihoods, the original SimAll lookup, the prior and
the Jacobian remain in the FP64 MH test. The foreground transition
follows using the accepted sky. The pilot always uses **all four**
dynamical directions for its metric. The reduced force cannot be
reported as a full derivative or passed off as one in NUTS.

## Computational changes

1. The early expansion and HyRex call receive the same inputs with
   the reionization key removed. All remaining parameters must have
   zero derivative with respect to optical depth. This condition is
   checked. Reionization and subsequent evolution retain the derivative.
2. The GPU receives one tangent of the background. The [modax
   integrator](evolution.py) advances a primal and one Enzyme tangent
   at each wave. It keeps the event and output-time corrections.
   One copy has no follower trajectories, so there is no relaxed
   step cap on a follower. The stage storage and directed elimination
   changes remain enabled.
3. The [low-wave kernel](../projection/long_waves.py) uses two columns.
   The [wave contraction](../projection/wave_sum.py) and the
   [lensing response](../projection/primordial.py) append the two
   primordial columns. The physical pullback is computed within the
   group. Only after transforming into the metric are the unwanted
   residuals omitted.

## CPU measurements

Use the first 24 pairs of the 384-row CLASS pilot, alternating
measurement order, with the same cell quadrature and Saha panels.
The CPU was shared with a separate reference calculation. Warm median
background times were 188.0 ms with four dynamical directions and
73.5 ms with the optical tangent alone. The median of paired speed
ratios was 2.57 and 23 of 24 pairs were faster. The first calls
took 84.6 and 51.1 seconds respectively.

The maximum of $|b-a|/(1+|a|)$ was below $8.55\times10^{-16}$
for background values and $4.94\times10^{-14}$ for retained
directions. Packed wave starts, cut times and initial states agreed
bit for bit. Encoded table and requested output-time discrepancies
were below $3.44\times10^{-18}$ and $1.81\times10^{-16}$ on the same
scale. These checks address the host part only.

The analytic tests compare the active kicks to a dense Jacobian of
a nonlinear example using a nondiagonal metric, an amplitude shear,
a discontinuity and a deliberately biased guide. They also check
the reverse orbit, fixed foreground residuals and both primordial
columns against the full projection formulas.

~~~bash
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.saha_replay \
  positions.npz tau-host.json --optical
python "$HMC/modax_pe/physical_run.py" optical "$WORK" \
  --positions positions.npz --install
~~~

See [the run instructions](RUN.md) for data, separate CPU checks
and checkpoint handling.
