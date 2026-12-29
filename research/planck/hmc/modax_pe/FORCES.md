# Separating perturbation arithmetic from optical approximations

[Precision mechanism](PRECISION.md) · [Batched evolution](BATCHES.md) ·
[Optics](../projection/OPTICS.md) · [Ensemble fixture](ENSEMBLE.md)

The [driver](force_pairs.py) evaluates four matched calculations. Its
inputs are fixed posterior positions. Every call
recomputes the CPU thermal history, the four tangent directions of
the modax perturbation solve, the lensed spectra and six physical
spectral columns, then evaluates the Plik TTTEEE, Commander TT and raw
SimAll EE likelihoods and the prior. There is no reconstruction
likelihood. The smooth derivative has 27 coordinates. SimAll affects
the value. An auxiliary secant is evaluated after the timer.

| Setting | Integration and factors | Radial and lensing projection |
|---|---|---|
| double_full | FP64 | Full FP64 |
| double_mixed | FP64 | Local FP32 and 0.125 angular correction in FP32 |
| single_full | FP32 with rewritten quotients | Full FP64 |
| single_mixed | FP32 with rewritten quotients | Local FP32 and 0.125 angular correction in FP32 |

The mixed optical comparison changes the integration algorithm as
well as precision. It uses the same angles and radial prescription
as the fixed expansion posterior. The single ODE comparison includes
the two equivalent quotient rewrites needed by the nested Enzyme
sweeps. Background production, projection input and output buffers,
the score and the contraction use the global JAX x64 configuration.
The horizon, physical species, 200 modes, switch schedule, 500 output
times and requested tolerances are common. Accepted steps can differ.

## Protocol

An independent fixture contains 96 ordered rounds of four chains.
The first eight positions coincide with the wide FP64 force check.
Use a stride of one to keep all positions. Strides of two, four or
eight select pairs of successive rounds at regular intervals. Within
each batch the projection order alternates. Each projection has its
own synchronized end-to-end wall time, including a fresh perturbation
solve. The two calls must have identical solver counters within each
precision. The first batch is excluded for each median. Only the
first method in the process incurs the common initialization. Peak
board samples cover both optical options in a process.

The [paired analysis](compare_forces.py) compares lensed spectra,
directly counts changes of calibrated EE table indices and reports
two gradient errors. The driver checks the raw scores against those entries. One
uses the original six-coordinate physical scales. The other asks
how much the linearized log density could change for a displacement
with covariance equal to the empirical covariance of the fixture.
For force difference $d$ in physical units and a centered matrix of
all 27 positions $X$ with $n$ rows, this statistic is

$$
\sqrt{d^T\widehat\Sigma d} = \lVert Xd\rVert_2/\sqrt{n-1}.
$$

This statistic is local. It does not estimate the acceptance rate.
We compute it with and without the proposal-only one-bin secant.
The [reweighting calculation](../reference/paired_endpoints.py) uses
the recorded three likelihood components as a common denominator.
It estimates how changing the numerical settings shifts each mean,
in units of the fixture SD. The Monte Carlo errors use paired linear
influences with the chain and time structure preserved. The reference
calculation itself has integration errors. Only comparing two settings
cannot determine absolute bias relative to the sky.

## Commands

Start in a fresh directory with the [pinned environment](README.md)
and the board monitor active. The last two arguments are the sample
stride and number of wave tiles. Use the settings recorded for a run.

~~~bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" forces "$WORK/positions.npz" 1 1
cp gpu_samples.csv out/
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.compare_forces out comparison.json
~~~

Then use the separate CPU environment.

~~~bash
CLIPY_NOJAX=1 python "$HMC/reference/verify_saved.py" "$DATA" cobaya.json \
    out/forces{double,single}/{full,mixed}_*.npz
~~~
