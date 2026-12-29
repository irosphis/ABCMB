# CLASS resolution at fixed optical depth

[Reference configuration](README.md) · [Earlier difference in spectral tilt](REPLAY.md) ·
[Direct modax replay](../modax_pe/ENSEMBLE.md)

Use the 96 groups of four historical posterior positions to test how
the reference affects interpretation of a solver comparison. There are
two separate operations. The [CPU replay](replay_resolution.py) uses
Cobaya, CLASS, and NumPy clipy. The [comparison](compare_resolution.py)
uses the same coordinates and original weights for all settings. It
can run independently from the solver.

The base is the exact configuration used for the CLASS posterior.
The next two levels apply the
[existing CLASS precision overrides](../forward/class_anchor.py),
REFINEMENT and TIGHT. They change the photon, polarization and neutrino
hierarchies, perturbation integration tolerances, time and wave sampling,
and multipole spacings. They preserve the original linear, lensed
physics and cosmological and nuisance input values, including the
optical depth. CLASS solves for the reionization redshift in all three
cases. The earlier [ten-input test](../forward/COMBINED.md) instead
supplied the reionization redshift from ABCMB.

For each setting the same full Plik TTTEEE, Commander TT and raw SimAll EE
scores are recomputed with lensing reconstruction disabled. The CPU
program independently re-evaluates the three component scores from the
exported spectra. It checks that the normalized prior matches the base
and that the conversion to the sampling convention is constant. The
output metadata includes digests of the original inputs. A repeat can
reuse complete files only if settings, versions and inputs agree.

For method $m$, if the recorded likelihood of position $x_i$ was
$L_0(x_i)$, the unnormalized importance weight is
$w_{im}=\exp(\log L_m(x_i)-\log L_0(x_i))$. The [paired
estimator](paired_endpoints.py) normalizes weights separately for
each method and estimates the uncertainty in the difference from
its paired influence sequence, accounting for within-chain dependence.
The [band attribution](spectral_shift.py) integrates the weighted
covariance with each score contribution along the path connecting
two methods. The shifts add to the overall difference. Different
contrasts reuse the same observations and have correlated errors.

The finer CLASS grids test sensitivity to the numerical reference.
Each resolution retains integration errors. The ABCMB comparison uses the same numerical settings as the
fixed expansion endpoint calculation in the associated replay.
The two codes still have independent thermal solvers, quadratures
and approximations.

## Commands

Set HMC to the research/planck/hmc directory, CONTROL to the paired-v31
CPU archive and MODAX to the selected paired modax folder. In the
separate reference environment run the following. Each worker needs
its own CLASS workspace. Set the worker count for available RAM.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CLIPY_NOJAX=1
export PYTHONPATH="$HMC:$HMC/reference"
for grid in refined tight; do
    python "$HMC/reference/replay_resolution.py" "$CONTROL" "$DATA" "$grid" "$grid" --workers 3
done
~~~

For an identity check, use level base with --rounds 1 in a new output
directory. For the analysis switch to the CPU JAX environment and run

~~~bash
unset CLIPY_NOJAX
export PYTHONPATH="$HMC:$HMC/..:$HMC/../../.."
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m reference.compare_resolution \
    "$CONTROL" "$MODAX" refined tight resolution.json --bands-data "$DATA"
~~~

Omit --bands-data to compare the recorded likelihoods without reading
the Planck installation. The band calculation additionally needs clipy.

## Resolution dependence on the 384 historical positions

[Numeric summary](resolution-summary.json) · [ABCMB run](../modax_pe/PLANCK.md) ·
[Separate reference posterior](CLASS-HMC.md)

The reference used CLASS 3.4.4.0, Cobaya 3.6.2 and clipy 0.16.
For each row below the signed change is the second weighted mean
minus the first, divided by the unweighted standard deviation of the
384 positions. Parentheses give one paired Monte Carlo standard error
in those units. All contrasts reuse the same positions. The likelihood
RMS is computed after subtracting the mean difference. The SimAll
column counts positions with a different total score for that component.

| Comparison | Log likelihood RMS | SimAll | Tilt | Hubble parameter |
|---|---:|---:|---:|---:|
| CLASS base to refined | 0.2354 | 332 | −0.1001 (0.0126) | −0.0681 (0.0124) |
| CLASS refined to tight | 0.0231 | 88 | −0.0078 (0.0012) | −0.0050 (0.0010) |
| CLASS base to tight | 0.2549 | 336 | −0.1079 (0.0136) | −0.0731 (0.0133) |
| ABCMB to CLASS base | 0.3110 | 266 | +0.0686 (0.0155) | +0.0052 (0.0162) |
| ABCMB to CLASS refined | 0.1661 | 335 | −0.0315 (0.0084) | −0.0629 (0.0085) |
| ABCMB to CLASS tight | 0.1663 | 335 | −0.0392 (0.0086) | −0.0678 (0.0084) |

The largest shift among the six basic parameters against tight CLASS is
in the Hubble parameter. Other shifts are −0.0211 (0.0091) for the
physical baryon density, +0.0510 (0.0082) for the physical CDM density,
+0.0040 (0.0094) for optical depth and +0.0237 (0.0093) for log amplitude.
The pairwise differences are small in posterior units but some are
resolved relative to the Monte Carlo errors. A change of sign in the
tilt invalidates an interpretation tied solely to the ABCMB solver.

The $1000 \leq \ell < 1500$ TT band contributes −0.08187 to the tilt
shift from base to tight CLASS. Its contribution from ABCMB to tight
CLASS is only −0.00007. For this last contrast the TT, TE and EE totals
are −0.02196, −0.02602 and +0.00936. Raw SimAll contributes +0.00039,
despite the large number of table changes. A decomposition into bands
and components identifies where a change occurs in the data. It does
not isolate a single numerical parameter among the CLASS overrides.

The refined and tight replays used three CPU workers. The median
worker times per position were 24.76 s and 57.06 s under changing
load. The tight calculation resumed after 63 of 96 four-row groups.
The paired comparison includes all 96 groups at each resolution.
These results concern fixed points and the original mixed ABCMB optics.
No posterior chain has been run here at the two finer CLASS resolutions.
Use the base grid to replay the previous reference chain and tight
CLASS to check sensitivity to the chosen reference settings.
