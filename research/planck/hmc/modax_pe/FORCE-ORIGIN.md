# Why a small spectral change can move a Planck gradient

[Computation](force_origin.py) · [Raw contributions](force-origin.json) ·
[Matched problem and conventions](DISCO.md)

## Separate two terms exactly

Consider the same coordinates, data and smooth likelihood on two
different sets of predicted spectra. Let $J_i=\partial C_i/\partial p$
and $u_i=\partial\log L/\partial C$ evaluated at $C_i$, with $i=A$
for moving FP64 ABCMB and $i=D$ for the DISCO comparison. Let $e_i$
be the explicit derivative at fixed spectrum, including the prior.
The six-parameter smooth force $g_i=J_i^\mathsf{T}u_i+e_i$ satisfies

$$
 g_D-g_A =
 \underbrace{\tfrac12(J_D+J_A)^\mathsf{T}(u_D-u_A)}_{\text{likelihood response}}
 +\underbrace{(J_D-J_A)^\mathsf{T}\tfrac12(u_D+u_A)}_{\text{theory columns}}
 + (e_D-e_A).
$$

This identity needs no local linearization. The averaging distributes
the cross term symmetrically. The likelihood response changes because
the two Boltzmann solutions land at different predictions. The
column term measures the effect of changing the derivatives when
contracted against the same mean spectral response. Both terms
depend on the physical and numerical conventions used to make each
spectrum. The raw lowE table is included in the likelihood but has
no force in this calculation.

## Results

We retained all six spectral Jacobian columns for the first eight
positions in each GPU calculation. The CPU replay of the smooth
gradient agreed with the T4 records to a maximum $1.01\times 10^{-12}$
after the fixed diagonal scaling in the results file. We flattened
these scaled six-dimensional forces over the eight positions.
For each term $v$ the signed projection is
$\langle v,\Delta g\rangle/\|\Delta g\|^2$. Projections add to
one and can be negative. Norm ratios do not add to one.

| Source | Signed projection | $\|v\|/\|\Delta g\|$ |
|---|---:|---:|
| Likelihood response at different spectra | 1.00141 | 1.00164 |
| Different physical derivative columns | -0.00141 | 0.02166 |
| Explicit coordinate terms | 0 | 0 |

The TT part of the first term at $500\le\ell<2000$ has signed
projection 0.96564. Grouping uses multipole and channel indices of
the spectral derivative, after all covariances and foreground operations.
The bands need not be statistically independent.

The two largest scaled coordinates are $\tau$ and $\ln(10^{10}A_s)$.
In the original physical coordinates, the least-squares coefficient
of the gradient change in $\tau$ on that in log amplitude, through
the origin, was $-1.99482$. The norm of their sum with coefficient
$+2$ on log amplitude was 3.25% of the optical-depth component.
This is the signature expected for the high-multipole amplitude
$A_s e^{-2\tau}$. It does not identify the cause of the spectral
offset. Recombination, radiation content, closure, precision and
projection conventions can all affect this combination.

A smaller gradient error will not in general correct a shifted target.
Conversely, the observed differences in smooth forces alone cannot
diagnose a failure of automatic differentiation. The attribution is
restricted to these eight points. Raw SimAll scores are evaluated in
the endpoint acceptance probability throughout.

## Reproduction

Use the matched GPU archive, full likelihood data and JAX scoring
environment in a fresh CPU process with the HMC directory and
reference modules on the Python path.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.force_origin out "$DATA" force-origin.json
```
