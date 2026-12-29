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
