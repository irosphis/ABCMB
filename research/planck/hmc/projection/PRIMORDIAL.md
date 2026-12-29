# Two primordial derivatives without two density tangents

[Implementation](primordial.py) · [Limber quadrature](lens_map.py) ·
[Six-column regression](test_primordial.py) · [Projection workspace](WORKSPACE.md)

**Status.** Experimental, off by default. An independent finite-difference
calculation checked the two identities below on synthetic histories.
The Python/JAX tests, physical Planck replay and GPU timing are pending.
No sampling speedup is attributed to this change.

## Where the extra work enters

The ABCMB perturbation stage already omits the two primordial seeds.
The shared projection used to extend the four density derivatives to
six by filling two columns with zeros before the lensing calculation.
The log amplitude and tilt then propagated through the same interpolation,
time grid and angular map as the other four coordinates.

For this linear matter model, the density transfer is independent of
the amplitude $A_s$ and tilt $n_s$. At a fixed geometry, write the
*discrete* ABCMB Limber integral as

$$
C_L^{\phi\phi}=\sum_j I_{Lj},\qquad
I_{Lj}=W_{Lj} \delta^2(k_{Lj},a_j)
       A_s(k_{Lj}/k_*)^{n_s-1},\quad
k_{Lj}=(L+1/2)/\chi_j .
$$

Here $W$ includes the trapezoid weights, factors of $k$ and
geometry. Define $M_L=\sum_j I_{Lj}\log(k_{Lj}/k_*)$. For a direction
that changes only the primordial parameters,

$$
D C_L^{\phi\phi}=(D A_s/A_s)\,C_L^{\phi\phi}+(D n_s)\,M_L .
$$

In particular $D_{\ln(10^{10}A_s)} C_L^{\phi\phi}=C_L^{\phi\phi}$.
The tilt weight uses the physical Limber query even if interpolation
clips the density outside its grid. The observer term retains the
original finite surrogate query and zero weight. Both moments use
the same ordered trapezoid. There is no extra approximation to the
transfer function, ionization history or the moving endpoint.

The implementation keeps the first four seeds, including their effects
on distances, the time grid and density interpolation. It reconstructs
the final two potential columns *before* angular lensing. The angular
map is nonlinear in deflection power. Scaling the lensed TT spectrum
itself by $D A_s/A_s$ would miss that response. The adjoint path also
keeps the direct amplitude and tilt derivatives of the primary spectra.

## Cost and limits

At eight positions, 500 times and 3,761 multipoles, a scalar intermediate
carrying six directional derivatives spans 90,264,000 entries across
the computation. Four derivatives span 60,176,000. The extra log moment
requires one additional reduction through the same quadrature. The
change leaves the number of solves, the angular transform and the
Planck likelihood fixed. XLA fusion, rematerialization, concurrent
workspace and zero elimination determine how much of the nominal
difference is visible on a device. The counts alone cannot predict it.

The shared projector and its one-cotangent version accept this option.
A nonzero seed in any other parameter in columns five or six invalidates
the affected row. The path requires the fixed scalar model, a positive
amplitude and ABCMB's linear matter power law. A nonlinear density fit,
running spectral index, isocurvature transfer or a new primordial
dependence in the background requires a new derivation. Keep the flag
disabled for such models. The original FP64 Metropolis endpoint is
independent of this option.

## Checks and replay

The independent calculation used two smooth synthetic matter histories
with $(\omega_b,\omega_c,h,\tau,\ln(10^{10}A_s),n_s)$ equal to
$(0.022,0.120,0.68,0.053,3.04,0.964)$ and
$(0.023,0.110,0.70,0.061,3.12,0.985)$. It evaluated all 3,761
multipoles starting at 2 at 500 equally spaced log scale factors.
The entries are the maximum absolute difference between the two
identities and a central difference, divided by the positive
$C_L^{\phi\phi}$, across both histories and all multipoles.

| Step | Log amplitude | Tilt |
|---:|---:|---:|
| $10^{-3}$ | 1.67e-7 | 8.98e-6 |
| $10^{-4}$ | 1.68e-9 | 8.98e-8 |
| $10^{-5}$ | 1.41e-10 | 8.62e-10 |

These numbers check the algebra in binary64. The independent calculation
uses $\ln a\in[-7+\omega_b,0]$, $\chi=(9300/h)(1-\sqrt a)$,
$aH=h/(3000\sqrt a)$, $k_*=0.05$ and $\omega_r=4.2\times10^{-5}$.
With $q=\min(k,3)$ it takes the synthetic transfer
$\delta=a(1+\tau q)q^2/(\omega_b+\omega_c+q^2)$. It uses the
linear matter fraction and Limber prefactors in
[ABCMB](../../../../abcmb/spectrum.py), with $\omega_m=\omega_b+\omega_c$
and $\omega_\Lambda=h^2-\omega_m-\omega_r$. The observer contributes
zero. These simple functions are an algebra fixture only.

The regression test supplied here exercises the actual ABCMB
interpolators on synthetic histories
with both low and high waves, a partial time block and mixed seeds.
Run from the pinned [research environment](../modax_pe/README.md).

~~~bash
export PYTHONPATH="$HMC:$HMC/..:$HMC/../../.."
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m pytest --import-mode=importlib \
    "$HMC"/projection/test_{primordial,bounded,shared_sky,adjoint_sky}.py
~~~

For a physical replay use a fresh directory per arm and the same
[matched inputs](../modax_pe/DISCO.md). The following command adds
only the moments to the bounded schedule. Omit the last argument for
the control. Both physical executions must complete and produce
matching proposal scores and gradients before comparing timings.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline \
    "$WORK/positions.npz" 4 2 6 "double single" off off off off off bessel bounded moments
~~~

The split HMC entry point accepts `--projection shared --limber-moments`.
Do not include the optional lowE secant in a comparison of smooth forces.
The original SimAll value remains in the score.
