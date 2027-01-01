# Switching on angular moments near horizon entry

[Hierarchy](frozen.py) · [First interval](horizon.py) · [Trial](horizon_trial.py) · [Reduction](horizon_results.py)

## Motivation

In the 48-position [five-source T4 replay](LIVE-SOURCES.md), the
physical anchor in the first interval took 1,956,002 accepted steps and
zero rejected steps. This count is for 7,872 trajectories, before
counting the extra sensitivity copies. The controller limits the step
in log scale factor. More than half of the elapsed device time for
the joint force was in evolution. Doubling the number of cosmologies
in a launch did not improve throughput.

DISCO-EB uses ordinary angular hierarchies. Its
[species implementation](https://github.com/cosmo-sims/DISCO-EB) sets the
four angular cutoffs to 15 with three massive momentum bins in DISCO-EB
2.7.0, the version used for the DISCO comparison. ABCMB uses 12, 10, 17 and 17
for the intensity, polarization, massless and massive hierarchies. The
angular state counts are similar. Simply matching these four numbers
does not eliminate the repeated early work. This experiment uses
ABCMB's own equations with a new, time-dependent angular approximation.

## Definition

Write $x=\log a$. At fixed Fourier wave number $k$ in inverse Mpc,
define the joining time

$$
x_J(k) = \min\{-7.5,\log[(2\times10^{-6}\,{\rm Mpc}^{-1})/k]\}.
$$

The numerical clock rounds this once to FP32. In radiation domination
$\eta\simeq a/(H_0\sqrt{\Omega_r}/c)$, so the expression estimates the
epoch before the phase $k\eta$ reaches unity. We also check the actual
ABCMB Hermite background at the join. If the phase is outside $(0,1]$,
the interval is out of order, or a physical observation would be
skipped, the trajectory is invalid. The same checks apply to the full
restart control.

The adiabatic initial conditions excite the lowest angular moments.
For free streaming the regular spherical Bessel solution obeys
$j_\ell(z)=z^\ell/(2\ell+1)!!+O(z^{\ell+2})$. At unit phase the
leading term of $j_7$ is about $4.93\times10^{-7}$. This argument
motivates the cutoff. The photon hierarchy includes collisions, and
the neutrinos are driven by the metric. A Bessel estimate alone gives
no bound on the Planck score.

Let $P$ retain the four metric and matter variables and multipoles
$0,\ldots,6$ in each of the six hierarchies. Let $E=P^\mathsf{T}$
insert zeros for the dropped moments. Within the new interval we solve

$$
 z' = P F(Ez, c, u(x), k), \qquad y(x_J)=E z(x_J).
$$

The stationary matter inputs $c$ are passed as parameters, including
their tangents. This is a projected 46-state system with zero incoming
seventh moments. The rest of the pre-fluid interval restores the full
100-state ABCMB hierarchy. The fluid and streaming systems still use
34 and seven active variables. The initial values and fixed-time
tangents of omitted moments must be exactly zero. The reported
error norm uses the original state count as its denominator.

The moving initial condition requires the same correction
$D_i y(x_0)-F(x_0)D_i x_0$ as in the full solver. Because $k$ is
fixed in these responses, $D_i x_J=0$. The new interval therefore
passes the lifted fixed-time derivatives directly to the original
reader. Physical UFA and fluid crossings, the discrete streaming
switch, all 500 observation times and their corrections remain
in the original code. A parameter-dependent wave grid would require
a different matching derivative.

## Controls and timing

The original, restart and short variants use identical encoded
backgrounds and the same six-column optical force. The restart control
solves all 100 equations on *both* sides of $x_J$. It restarts the
adaptive controller and reattaches the sensitivity copies to the
anchor exactly as the short solver does. Compare short with restart
to isolate the projection, and restart with original to quantify the
extra integration boundary. A changed step history can alter physical
derivatives even when the differential equations are identical.

Use the [matched 48 positions](BAND-FORCE.md). Each system warms once.
The six possible visit orders and their reverses put each system twice
in each timing slot. The timer synchronizes the device. Each method has
12 measurements on six groups. The cost includes the entire physical
evolution and the separate projection and scoring operation. It excludes
host preparation, diagnostic copies and compilation. The original SimAll
lookup is included in the likelihood. Only smooth terms are differenced.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" horizon-force "$POSITIONS"
for arm in original restart short; do
    CLIPY_NOJAX=1 "$CPU_PYTHON" -m reference.verify_saved "$DATA" \
        "$arm-cobaya.json" out/horizon/"$arm"_*.npz
done
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu MODAX_TARGET=cpu \
    python -m modax_pe.horizon_results out . horizon.json
~~~

This opt-in experiment leaves ABCMB's installed models and sampling
presets unchanged. Its saved records distinguish the extra time
interval from the four physical ones.
