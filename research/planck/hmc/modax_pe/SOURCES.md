# Moving the optical boundary inside the wave loop

[Implementation](source_tiles.py) · [Host replay](source-host.json) ·
[Matched device experiment](source_profile.py) · [Thermal dispatch](stream.py) ·
[Direct observation inside the ODE save](PHYSICAL-SAVES.md)

## Which information the next stage actually consumes

The standard scalar compact reader returns 25 moments per mode and
time, after substituting any frozen states and accounting for moving
save times. A general transfer-function client may need each of these.
This Planck CMB calculation consumes a much smaller set. Let $U_k$
be the state, $t_i(p)$ a save time and $b$ the background. Define

$$
     Z_{ik} = F\big(U_k(t_i),t_i,b,p,k\big)
           = (A,B,C,P,\delta_m)_{ik}.
$$

Here $A,B,C,P$ are the [four ABCMB scalar sources](../projection/CHANNELS.md).
They are evaluated on the sparse perturbation modes. The factors $q^{-2}$
and $q$ at the **transfer** wave number remain outside interpolation.
The matter density contrast $\delta_m$ supplies the linear lensing
potential on the full wave grid. It includes the matter-only modes above
the CMB grid and the final matter sample at the observer. The optical
integral omits that last position as in the standard reader.

Each row of $F$ depends on just one mode once a time and background
have been supplied. It therefore commutes with collecting disjoint
wave tiles. For a moving sample,

$$
  D_j Z_{ik}=F_U(v_{kj}+\dot U_k D_j t_i)
         + F_t D_j t_i+F_b D_j b+F_{p_j}.
$$

[The event code](events.py) has already added the $\dot U_k D_j t_i$
term to the returned sensitivity. The new emitter passes that sensitivity
and the moving time, background and parameter derivatives to ABCMB's
own table reader and then to the source function. No second slope
correction is applied. A static wave number has zero derivative.
The original RSA substitutions, photon and neutrino terms, velocity
derivative and metric calculations still run for each input.

## Storage and execution

With four tiles, one invocation handles 51 modes. The four artificial
lanes from padding across all tiles are dropped. The persistent array
in the scan contains five fields. The 25 moment fields and the
additional states needed to move the samples still exist temporarily
inside the tile. For 8 rows with 200 modes, 500 outputs and five FP64
columns, the two final arrays would use 800,000,000 and 160,000,000
bytes respectively. Only the second one crosses the new boundary.
This reduces live output storage by 80%. Allocator and board peaks
also include the per-tile trajectories, upstream inputs and radial
tables. The measured GPU benefit may therefore be smaller.

DISCO evaluates its own temperature, polarization and potential
combinations in a modax save hook and emits seven fields including
opacity, optical depth and conformal time. The new ABCMB path retains
the HyRex background once per cosmology and evaluates its own $F$
immediately after the modax tile. This preserves the exact upstream
species functions and moving-time correction without porting them a
second time into a Numba callback.

## Results at fixed histories

For the two [early-system histories](EARLY.md), the largest
$|\Delta Z|/(1+|Z|)$ over the values and four physical directions was
$5.66\times10^{-14}$ for four tiles versus all modes together.
We passed the new outputs through the factored moving FP64 projection
and compared them with the native 25-field moving FP64 projection,
using all lensing angles. The comparison includes a different order
of the linear products. Maximum observed discrepancies were

| Quantity | Maximum |
|---|---:|
| Temperature $D_\ell$ in microkelvin squared | $9.93\times10^{-10}$ |
| Relative L2 change of a $D_\ell$ derivative | $3.89\times10^{-13}$ |
| Complete Planck log likelihood, absolute | $1.31\times10^{-10}$ |
| Scaled smooth force, relative L2 | $1.29\times10^{-11}$ |
| Separate CPU Cobaya evaluation of those same spectra, absolute per component | $1.14\times10^{-12}$ |

The two points check the output transform independently of the ODE.
They do not establish performance or posterior accuracy.

## Using the new path

Pass `--emit-sources` with `--projection linear` or
`--projection shared` to the [split driver](run_split.py). A wave
tile count above one provides the storage benefit during assembly.
This option applies to the force. Endpoint acceptance still uses the
unmodified moving FP64 optics and the original SimAll values.

The [pipeline driver](run_pipeline.py) accepts `--source-tiles 4`.
The two paths use matching tile indices and the same physical inputs
and angular grid. The six batches alternate run order. Compare the
sum of integration and projection times, since the boundary moves.
The report includes the compiled allocation estimates, output sizes
and full scores. Counts and statuses must match. Use
`--host-workers 2` to measure independent thermal pairs on two CPU
workers with ordered delivery. Each worker selects the CPU explicitly,
even inside a callback from a compiled GPU trajectory. The measurements
include thread creation and synchronization. The callback checks all
packed fields against sequential evaluation. The default worker count
remains one.

The [two-worker CPU run](host-pairs.json) processed the first 64
physical rows as eight batches of eight, with the delayed optical-depth
derivative. Both packed buffers were identical in both modes for every
batch. The mean joint time fell from 2.430 to 1.943 s and the median
from 2.245 to 1.999 s. For values the means were 0.623 and 0.561 s,
but the medians were 0.600 and 0.602 s. Other processes shared the
host. These are CPU producer times with two logical processors allowed
by affinity. They do not predict a speedup on a particular Colab CPU.
