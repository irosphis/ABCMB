# How interpolation changes a full Planck chain

[Numerical record](primary-t4.json) · [First matched spectra](../projection/MULTIPOLES.md) ·
[Independent replay](PRIMARY-REPLAY.md) · [Measured revision](https://github.com/irosphis/ABCMB/tree/8c032a03b5924b6ec40f3e8a2d49c86aa3501f45) ·
[Corner plot](https://drive.google.com/file/d/18FVNZUpmqOTDXPG1mi6CcoX7hBdGyr6w/view) ·
[CLASS overlay](https://drive.google.com/file/d/1d-FVaBg3qqDsNsqO3wxWIcFMkcmlk40h/view)

A fifth-degree interpolation matrix for the primary unlensed
$C_\ell$ reduces the Hubble parameter estimate by
**0.0415 ± 0.0035 km/s/Mpc** in paired HMC runs. The uncertainty on
this change is the standard error across the 32 paired chain means.
The marginal posterior standard deviation of H0 is 0.617 km/s/Mpc.
These two uncertainties answer different questions.

## What changed

Both runs solve the physical equations, use FP64 moving projections
and evaluate Planck 2018 Plik TTTEEE, Commander TT and the raw
SimAll EE table at each proposed endpoint. Both compute lensed CMB
spectra without a lensing reconstruction likelihood. At the interface
between the line-of-sight integrals and lensing, a fixed linear map
expands 130 primary multipoles to 3,761. Changing this matrix changes
the numerical target. It adds no Boltzmann solves. The size of every
matrix product stays the same.

Use the 32-chain [multiple-try](MULTIPLE-TRY.md) control, seed
728391, with `--endpoint-sky ordered-combined`. Add
`--primary-spline quintic` for the new run and use a fresh output
directory. The matched draws have common initial rows, derivative
bank, random streams and metric. The check includes all 12,288
decisions. The principal decisions changed 805 times and conditional
foreground decisions changed 195 times. After trajectories separate,
later decision changes need not be direct effects of interpolation
on identical physical inputs.

## Paired change in posterior means

Each entry is the quintic mean minus the cubic mean in units of the
control posterior standard deviation. The first column comes from
reweighting 768 positions of a different 16-chain population. The
second uses the two full runs with their own acceptances. The third
compares the quintic chain with the independently sampled CLASS
control and uses pooled Monte Carlo standard errors as units.

| Parameter | Earlier 768-point estimate | Paired 32-chain shift | Quintic vs CLASS in MCSE |
| --- | ---: | ---: | ---: |
| Baryon density | −0.02191 ± 0.00364 | −0.02604 ± 0.00508 | +1.22 |
| Cold matter density | +0.05234 ± 0.00390 | +0.05692 ± 0.00555 | +0.45 |
| H0 | −0.06129 ± 0.00407 | −0.06683 ± 0.00566 | −0.45 |
| Optical depth | +0.01151 ± 0.00359 | +0.01112 ± 0.00667 | +1.58 |
| Log amplitude | +0.02282 ± 0.00380 | +0.02313 ± 0.00508 | +1.06 |
| Scalar index | −0.04364 ± 0.00373 | −0.05122 ± 0.00694 | −1.64 |

The six signs agree between the reweighting estimate and the new chains.
The CLASS sampling control has finite Monte Carlo uncertainty and uses
the original CLASS configuration. The tighter CLASS spectra in
[paired resolution studies](../reference/PHYSICAL-PAIRS.md) test for
smaller residuals. Optical depth remains sensitive to the thermal
calculation and to the final lowE bins.

## Cost and diagnostics

| Metric | Cubic | Quintic |
| --- | ---: | ---: |
| Warm seconds for all 32 proposals | 5.7441 | 5.8167 |
| First process start to last draw, s | 2,722.95 | 2,716.65 |
| Peak sampled board memory, MiB | 5,083 | 5,083 |
| Primary acceptance | 77.34% | 77.60% |
| Foreground acceptance | 98.16% | 98.38% |
| Maximum rank split R-hat | 1.00866 | 1.00789 |
| Minimum bulk ESS | 3,299 | 3,385 |
| Minimum tail ESS | 2,905 | 3,397 |
| Minimum bulk ESS/s charging the pilot | 1.049 | 1.079 |
| Minimum tail ESS/s charging the pilot | 0.924 | 1.082 |

Each run retained 288 of 384 draws per chain. The pilot charge adds
421.17 s to each time. It covers the reusable ABCMB physical derivative
calculation. The proposal uses a frozen affine response in nine
coordinates and the acceptance test uses the newly computed full
physical target. Foregrounds are updated separately at the retained
sky. Each call still needs CPU background and thermal work. The
1.26% difference in warm time between allocations provides little
evidence of an interpolation cost. See the matched projection tests
for a controlled timing comparison.

Of 12,288 principal decisions in the quintic run, 3,077 would change
if the SimAll term were removed while holding proposals and uniforms
fixed. The 256 reverse checks had zero lowE changes and a maximum
absolute log-ratio residual of 1.25e-6 or less. CPU Cobaya rescoring
of 3,152 vectors agreed within 5.92e-12 per component. The CPU wrapper
and GPU use clipy. This checks the interface only.

Raw archive in the owner's Drive

[Part 1 of 5](https://drive.google.com/file/d/1TJW04fk5EX_icUMZoFL-YLWyXnoGVQZD/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1pnMllF9UeKd5OQkV9NBfG2rfbjX_zaox/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1sYLLetCZ3noeoOeeb2cxrV8YoNAOLNhy/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1_XJGMyqv5yVebr0c1-4eyn5dvj3OMSDm/view) ·
[Part 5 of 5](https://drive.google.com/file/d/1AVC_NIVmxuNdRBFyTO4alwhSDpXc8bco/view)
