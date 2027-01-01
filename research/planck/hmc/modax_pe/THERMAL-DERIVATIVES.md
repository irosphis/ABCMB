# Hydrogen clock derivatives on a common physical grid

[Controller](THERMAL-CLOCK.md) · [Thermal columns](thermal_columns.py) ·
[CPU replay](thermal_lu_replay.py) · [Fixed-response posterior](BINARY-HMC.md)

**The density directions need more work.** On a six-position CPU check
the electron-fraction response to reionization optical depth agreed
with centered finite differences at the expected second-order rate.
In the two matter-density directions, decreasing the differencing step
made the agreement worse. A small relative discrepancy between two
analytic response columns alone cannot certify either column.

## Measured inputs and units

The FP64 CPU run compared the mapped Kvaerno3 control against hydrogen
Rodas5P with the [binary duration rule](thermal_clock.py). The latter
also uses parallel dense output. Helium keeps Kvaerno3. Both used the
164-mode physical model and 72 pairs selected by the
[thermal replay reader](thermal_value_replay.py). The comparison
evaluated the installed interpolators at 6,145 common knots in
$\log a\in[-12,0]$. The largest scaled differences $|b-a|/(1+|a|)$
from the mapped control were as follows.

| Quantity | Value | Four derivative columns |
|---|---:|---:|
| Electron fraction | 5.23e-7 | 5.10e-5 |
| Matter temperature | 8.90e-6 | 8.22e-4 |

For the directional check, the first, middle and last pair (indices
0, 36 and 71) give six positions. Let $s_i$ be 0.00015, 0.0012, 0.006
and 0.007 in the order $\omega_b,\omega_c,h,\tau$. For a dimensionless
radius $r$, define the derivative vector $g$ and discrepancy $E$ by

$$
g=s_i\,\partial_i f(x),\qquad
E(r)=\frac{\left\Vert[f(x+rs_i e_i)-f(x-rs_i e_i)]/(2r)-g\right\Vert_2}
{\Vert g\Vert_2}.
$$

The norm runs over all six positions and all common physical knots.
Both independent rows move in the same parameter direction. Every
displaced value is taken from the joint primal and derivative program.
The four columns are compared separately. The effective slope in
the last column uses $p=\log(E(0.1)/E(0.00625))/\log(16)$.

| Direction | Field | Integrator | E(0.1) | E(0.025) | E(0.00625) | p |
|---|---|---|---:|---:|---:|---:|
| omega_b | xe | Mapped Kvaerno3 | 0.00001796 | 0.00004374 | 0.00004034 | -0.29 |
| omega_b | Tm | Mapped Kvaerno3 | 0.01768 | 0.08623 | 0.1458 | -0.76 |
| omega_b | xe | Binary hydrogen | 0.0001497 | 0.0004406 | 0.002085 | -0.95 |
| omega_b | Tm | Binary hydrogen | 0.07573 | 0.3695 | 1.115 | -0.97 |
| omega_c | xe | Mapped Kvaerno3 | 0.00002869 | 0.0001921 | 0.0004904 | -1.02 |
| omega_c | Tm | Mapped Kvaerno3 | 0.1061 | 0.5854 | 0.7592 | -0.71 |
| omega_c | xe | Binary hydrogen | 0.0001843 | 0.0005955 | 0.002288 | -0.91 |
| omega_c | Tm | Binary hydrogen | 0.6231 | 2.253 | 8.718 | -0.95 |
| h | xe | Mapped Kvaerno3 | 1.345e-7 | 8.552e-9 | 1.462e-9 | 1.63 |
| h | Tm | Mapped Kvaerno3 | 0.000001203 | 2.712e-8 | 1.622e-7 | 0.72 |
| h | xe | Binary hydrogen | 1.502e-7 | 8.53e-9 | 8.657e-10 | 1.86 |
| h | Tm | Binary hydrogen | 3.994e-7 | 6.596e-9 | 9.19e-9 | 1.36 |
| tau | xe | Mapped Kvaerno3 | 0.00541 | 0.00034 | 0.00002126 | 2.00 |
| tau | Tm | Mapped Kvaerno3 | 0.001356 | 0.00008504 | 0.000005422 | 1.99 |
| tau | xe | Binary hydrogen | 0.00541 | 0.00034 | 0.00002126 | 2.00 |
| tau | Tm | Binary hydrogen | 0.001356 | 0.0000851 | 0.000006296 | 1.94 |

These are rounded measurements retained from the console before the
execution host disconnected. The full JSON had been written locally
but its archive was unverified. The slopes use the displayed values.
Host timings under concurrent load are omitted.

## Interpret the failure

A smooth centered stencil has $E(r)\propto r^2$ while truncation error
dominates. A roughly constant perturbation of the numerator contributes
a term proportional to $1/r$. For the binary matter-temperature response
to cold dark matter, $r E(r)$ was 0.0623, 0.0563 and 0.0545. The error
exponent of −0.95 is consistent with a numerical floor in the values
sampled by the stencil. Changing adaptive steps, phase transitions,
dense output or interpolation could all contribute. The three radii
do not identify which mechanism dominates. The mapped control also
loses agreement in these directions, though less rapidly.

An error of 8.718 divides by a small derivative norm. The maximum
absolute discrepancy for this direction, scaled by $1+|T_m|$, was
6.43e-4 or less across the three radii. Neither measure by itself
sets the error in the CMB spectra or in the log posterior. A derivative
localized to a narrow redshift interval can have a different effect
than a broad residual. The [fixed-response comparison](BINARY-HMC.md)
checks a change in the numerical target, while the present test
examines live derivatives.

## What to measure next

The extended replay also extracts the three actual perturbation
coefficients at the common knots. With $G=1/(aH)$ these are
$G/\tau_c$ (opacity), $(4\rho_\gamma/3\rho_b)G/\tau_c$ (drag) and
$c_s^2G$ (sound speed term), using the definitions in
[coefficients.py](../operator/device/coefficients.py). The replay
checks that the background grid contains the requested times exactly.
It records the largest scaled discrepancy and its redshift, the
pair and row, and separate errors for stencils that do and do not
change the saved lengths of either HyRex table. Matching lengths
still allow different adaptive knots.

The coefficient and length-stratified measurements are pending.
A full follow-up needs the same perturbations propagated through the
ODE, lensing and smooth scores. The discrete SimAll table still
belongs in the Metropolis test, outside this gradient comparison.

Use the [same physical replay population](PRIMARY-REPLAY.md) in the
[locked environment](RUN.md). From the HMC directory, with the
repository and HMC paths on PYTHONPATH, run the following commands.

~~~bash
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu MODAX_TARGET=cpu
python -m pytest -q modax_pe/test_thermal_secants.py
python -m modax_pe.thermal_lu_replay replay.npz binary host-binary.json
~~~
