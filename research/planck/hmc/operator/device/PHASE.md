# A phase-dependent step ceiling before the first source sample

[Measurements](early-phase.json) | [Controller](evolve.cu) |
[Paired GPU evaluation](../../forward/evolution.py)

An optional `--phase-limit` requires aligned Rodas5P. It is disabled
by default. No component of the error norm, no state equation, no source
sample and no transition is removed.

## Cost diagnosis

For the first two fixed Planck inputs, a direct C++ host implementation
of the scalar equations, a Thomas solve and a pivoted four-row feedback
solve generated 208,973 adaptive trials over 400 wave trajectories.
126,155 trials hit the upper bound of 0.03 in log scale factor.
71,559 began before the first saved time. The fractions overlap.
Of the 104,163 trials preceding the massless fluid switch, 94.9% hit
the ceiling. In contrast, both fluids were active before radiation
streaming in 62,456 trials, of which only 13.7% reached it.

Raising the ceiling to 0.5 everywhere reduced the count to 137,111
but raised the rejection fraction from 5.69% to 14.68%. The default
ceiling also protects the dense interpolation near the visibility
peak. A uniform increase is a poor way to isolate the smooth initial
interval.

## Controller

Write $x=\ln a$. The dimensionless phase frequency for a wave is
$\omega=k\,d\tau/dx=k/(aH)$ in the solver's units. The extra room
in the step ceiling goes to zero as $1/\omega$ for rapid oscillations.
Let $x_s$ denote the first requested output, $x_n$ the next step origin,
and $u=\mathrm{clip}(2(x_s-x_n),0,1)$. The proposed ceiling is

$$
 h_{\max}=0.03 + u^2(3-2u)\frac{0.1}{\sqrt{1+\omega^2}}.
$$

The extra scale is a numerical choice, not an error bound. Frequency
comes from the previous trial's left-end background, already available
for the factorization. The controller applies the ordinary acceptance
test and still clips to each transition. Once $x_n\ge x_s$ the ceiling
is exactly 0.03. The trial mesh remains detached for derivatives,
with the existing moving-boundary tangent prescription.

## Two direct host solves per choice

Both inputs used the moving FP64 radial integral, full angular lensing
and the full three-component Planck likelihood without reconstruction.
The two baseline histories used the same binary as the trial variants.
The last two diagnostic controllers have no public CLI option.

| Variant | Trials | Rejection fraction | Log likelihood change, first and second sky |
| --- | ---: | ---: | --- |
| 0, baseline | 208973 | 0.0569 | 0, 0 |
| 3, phase ceiling | 175538 | 0.0760 | -0.000655, +0.000009 |
| 5, half extra scale with allowed step shrinkage | 181164 | 0.0421 | -0.000220, +0.000937 |
| 6, shrinkage alone | 208084 | 0.0360 | +0.001481, +0.002062 |

The shrinkage check allowed the controller to propose a factor in
[0.5, 3] after accepted trials. The default interval is [1, 10].
Trial count alone cannot predict batch time because trajectories
stop independently. The GPU benchmark includes both sensitivities
and three finite-difference scales for the phase ceiling.
