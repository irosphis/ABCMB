# Moving-grid projection on a Tesla T4

[Measurements](moving.json) · [Kernel](radial.cu) · [JAX adapter](radial.py) · [Finite differences](../forward/difference.py) · [Full transition](../run_forces.py)

For two simultaneous cosmologies the warm forward path took **1.984 s**
using the physical moving grid, and 1.306 s with the frozen radial table.
The four warm rounds of a separate two-chain HMC pilot averaged 10.480 s.
All accepted states in this pilot use the moving grid. The table is used at
the intermediate kick only.

## What changed

The kernel assigns one thread to each combination of cosmology, transfer
wavenumber and projected multipole. Adjacent threads read consecutive
wavenumbers. It accumulates the temperature and polarization transforms
directly from four source fields at 499 distances. The evolution saves
500 times and the transfer source omits the observer. The argument of each radial function changes with the cosmology.
The same thread evaluates the analytic response to a change in distance,
and combines it with the response of the sources.

$$
T_\ell(k)=\sum_{j,a} S_{ja}(k) \phi^a_\ell(k\chi_j), \qquad
\delta T_\ell=\sum_{j,a}\left(\delta S_{ja}\phi^a_\ell+
S_{ja}k\delta\chi_j\,(\phi^a_\ell)'\right).
$$

Here $S$ includes the quadrature weight. The derivative uses ABCMB's
analytic Bessel identities, which need not be the pointwise derivative
of the cubic interpolation formula. The four dynamical directions share
the radial values. The primordial amplitude and tilt enter the subsequent
spectral integral. The angular Wigner functions are fixed independently
of the physical parameters.

## Controlled forward comparison

The [moving projection commit](https://github.com/irosphis/ABCMB/commit/41f02b2e02951431992deb9cbb9eb7f5e55d54de)
used JAX 0.8.1 on a Tesla T4 with 15,360 MiB and driver 580.82.07.
All rows reuse the same two CPU backgrounds and two GPU perturbation
histories in each batch. Solve cost per batch was 0.2295 s for the
background including transfers and 0.8803 s for 400 adaptive trajectories
with 103 physical states apiece. Values are means over four warm pairs
after the first pair. They exclude likelihood, serialization and compilation.

| Method | First projection (s) | Warm projection (s) | Warm forward (s) |
|---|---:|---:|---:|
| Original JAX | 21.850 | 2.876 | 3.986 |
| JAX with angular cache | 16.189 | 2.686 | 3.796 |
| Frozen FP32 radial | 14.431 | 0.383 | 1.492 |
| Frozen radial and angular | 8.319 | 0.196 | 1.306 |
| Moving FP64 CUDA and angular | 6.903 | 0.874 | 1.984 |

The first model setup took 98.98 s. First background and perturbation
calls took 56.73 and 14.11 s. CUDA bindings for the ODE and projection
took 3.77 and 2.72 s. The angular table was 1,322.28 MiB. The moving
projection used 14.89 MiB of tables versus 2,470.63 MiB for the frozen
operator. JAX's peak across this five-variant comparison was 4,366.75 MiB.

The [earlier DISCO](../forward/CHORD.md) warm forward pair took 0.07888 s.
Ratios across these different T4 sessions are 25.1 for the moving path
and 16.6 for the frozen path. DISCO took a supplied reionization redshift.
The numerical accuracy, physical approximations and precision differ.
Against the [common tight CLASS reference](../forward/COMBINED.md) the
centered RMS differences in full Planck log likelihood were 0.26642
(moving), 0.26631 (frozen) and 0.66187 (DISCO). These are local results
on ten predeclared positions. They do not establish equal posterior accuracy.

## HMC and derivative checks

The two pilots used 27 free parameters with the same priors, the same
initial positions, the same random seed, step size 0.65, and two leapfrog
steps. The second used the CUDA moving grid at the endpoints. Both used
the warp solver, mapped CPU recombination, FP64 angular cache and a
fixed FP32 radial table for the interior force. The full data combination
is Plik TTTEEE, Commander TT and raw SimAll EE. The CMB spectra include
lensing. The reconstruction likelihood is off.

| Pilot | First round | Rounds 2 to 5 | Endpoint projection with derivatives | Peak JAX | Peak board at 1 Hz |
|---|---:|---:|---:|---:|---:|
| JAX endpoint | 17.16 s | 14.233 s | 5.470 s | 6,671 MiB | 11,441 MiB |
| CUDA endpoint | 12.35 s | 10.480 s | 1.939 s | 6,689 MiB | 11,439 MiB |

Sessions were separate. Timed transitions end at device synchronization.
The first pilot continued for eight rounds and accepted 11 of 16
proposals. The second accepted 7 of 10. The CPU reconstruction of each
transition reproduced all decisions. Removing the original lowE term
would have changed 5 and 3 decisions respectively. These short trials
measure the kernel only.

For identical ten-point inputs, changing the projection changed the
full log likelihood by at most $7.01\times10^{-11}$, with no lowE
changes. The largest relative spectral Jacobian norm difference was
$1.19\times10^{-13}$. The largest scaled force coordinate difference
was $1.33\times10^{-10}$. Comparing the entire CUDA path with the earlier
shared JAX path gives a larger maximum log-likelihood change of 0.001581.

For two seeds, varying the inputs to the likelihood along supplied
spectral tangents gave maximum absolute component errors of $1.51\times
10^{-5}$, $2.62\times10^{-7}$ and $6.33\times10^{-9}$ at steps of
0.04, 0.004 and 0.0004 in proposal units across 27 directions. Repeating
the **entire physical solve** on the first seed gives the following
absolute discrepancies for the sum of smooth terms.

| Direction | 0.4 | 0.12 | 0.04 |
|---|---:|---:|---:|
| Baryon density | .001530 | .005100 | .005175 |
| Cold dark matter density | .003187 | .000459 | .006847 |
| Reduced Hubble constant | .000244 | .000326 | .000121 |
| Optical depth | .007572 | .000977 | .000354 |
| Log primordial amplitude | .007593 | .001045 | .000490 |
| Scalar tilt | .000143 | .000126 | .000114 |

The density derivatives do not converge monotonically as the step shrinks.
Forward-only and differentiated seed spectra differ by as much as
0.00145 in $D_\ell$ in squared microkelvin. The [data file](moving.json)
retains separate TT, EE, BB and TE diagnostics, absolute TE residuals and
raw lowE jumps. The zero derivative of a table lookup is excluded.

## Reproduction

Use the [locked environment](../operator/device/README.md) in
research/planck. Set PYTHONPATH and device flags as in
[the forward instructions](../forward/DEVICE.md). A matched control
folder holds the [seed and two archived moves](../stage/points.json).
When only a timed pilot is needed, omit the positions option.

~~~sh
export CONTROL="$PWD/frozen-positions"
python - <<'PY'
import json, os
from pathlib import Path
import numpy as np

folder = Path(os.environ["CONTROL"])
folder.mkdir(exist_ok=False)
d = json.loads(Path("hmc/stage/points.json").read_text())
np.savez(folder/"seed.npz", x=d["seed_x"])
for i, m in enumerate(d["moves"]):
    np.savez(folder/f"hmc_{i}.npz", **{f"x_step{j}": v for j, v in enumerate(m["positions"])})
(folder/"summary.json").write_text(json.dumps(d))
PY
JAX_PLATFORMS=cuda,cpu python hmc/run_forces.py \
  --data "$PLANCK_DATA" --out moving-hmc --grid sparse \
  --implicit-mode shared --indexed-saves --row-major --compact-history \
  --cuda-evolution --warp-evolution --map-recombination --host-background \
  --angular-cache --cuda-projection --steps 2 --rounds 5 \
  --interior-table float32 --positions-from "$CONTROL"
JAX_PLATFORMS=cuda,cpu python hmc/forward/device.py moving-forward \
  --map-recombination --warp-evolution --cuda-projection --differences
JAX_PLATFORMS=cpu python hmc/forward/difference.py moving-forward \
  moving-hmc/seed.npz --data "$PLANCK_DATA" --out difference.json
JAX_PLATFORMS=cpu python hmc/check_score.py --data "$PLANCK_DATA" \
  moving-hmc/seed.npz components.json
JAX_PLATFORMS=cpu python hmc/replay.py --data "$PLANCK_DATA" \
  --out moving-hmc --report replay.json
~~~
