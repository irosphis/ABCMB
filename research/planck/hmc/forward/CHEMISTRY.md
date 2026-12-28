# Specializing the CPU hydrogen calculation

[Code](../atomic_rates.py) | [CPU benchmark](chemistry.py) | [Raw CPU results](chemistry.json)

The optional `--atomic-rates` flag affects the ABCMB endpoint in
`run_tangent.py`. It does not modify installed packages. This study
uses hyrexy 0.2.0, JAX 0.8.1 and FP64. Both the original and specialized
calculations map cosmologies on CPU. They keep the helium history,
redshift thresholds, integration tolerances, saved grid and recombination
model. Only two hydrogen methods are overridden.

## Effective rates

Log radiation temperature and matter-to-radiation temperature ratio
have uniform table axes. Compute the two cell coordinates once, interpolate
both log recombination coefficients together, use the final temperature
ratio column for detailed balance and reuse the log radiation temperature
coordinate for the 2p to 2s transition. The four Swift columns share one
index and interpolation weight. Reject unexpected table layouts.
Constant extrapolation is preserved. The tables are piecewise linear.
Derivatives at exact knots can depend on the one-sided convention.

## Population balance

Write $s=\Lambda_{2s,1s}$, $p=R_{\rm esc}/(1+\Delta)$,
$r=R_{2p,2s}$, $u=s+\beta_s$ and $v=p+\beta_p$. Subtract the
thermal populations $(q,3q)$ with $q=(1-x_e)e^{-E_{21}/T_\gamma}$
from the two unknown populations. The residuals $y_s,y_p$ satisfy

$$
\begin{bmatrix}u+3r & -r\\-3r & v+r\end{bmatrix}
\begin{bmatrix}y_s\\y_p\end{bmatrix}
=
\begin{bmatrix}n_H x_e^2\alpha_s-\beta_s q\\
n_H x_e^2\alpha_p-3\beta_p q\end{bmatrix}
=\begin{bmatrix}f\\g\end{bmatrix}.
$$

Summing the original rate equations eliminates the internal transitions.
The determinant is $D=uv+r(u+3v)$. It has no subtraction of $3r^2$.
The ionization derivative follows from $-(s y_s+p y_p)/H$,

$$
\frac{d x_e}{d\ln a}=
-\frac{[s(v+r)+3pr]f+[sr+p(u+3r)]g}{H D}.
$$

This avoids a general linear solve inside the adaptive ODE and reduces
cancellation when ionization and capture nearly balance. The equations
follow directly from the pinned HyRex implementation. See also
[Ali-Haimoud and Hirata, 2010](https://arxiv.org/abs/1006.1355).

## CPU control

Run from research/planck with the repository, this directory and hmc
on PYTHONPATH. Set JAX_PLATFORMS=cpu and JAX_ENABLE_X64=true.

```bash
python hmc/forward/chemistry.py results/chemistry
```

Five pairs from the fixed Planck fixture were evaluated in alternating
order. Cold calls are recorded separately. The medians below use the four
warm pairs. The first run reused a prepared model on a shared four-vCPU
host. Process CPU time excludes most scheduling delays. It includes CPU
threads in the current process and excludes other processes.

| Stage per pair | Native CPU s | Specialized CPU s | Native wall s | Specialized wall s |
| --- | ---: | ---: | ---: | ---: |
| Background | 0.358 | 0.109 | 0.694 | 0.222 |
| Background and active tangents | 1.294 | 0.768 | 2.012 | 0.984 |

Maximum absolute differences over the ten cosmologies were
$1.68\times10^{-12}$ in ionization, $2.91\times10^{-15}$ eV in matter
temperature, and $1.38\times10^{-9}$ in recombination log scale factor.
The respective tangent bounds were $3.68\times10^{-11}$,
$2.02\times10^{-13}$ eV and $5.29\times10^{-7}$ per input unit.
The inferred reionization redshift agreed exactly in this run.
These measurements stop at the background. An adaptive perturbation
solve can change trial sequences in response to roundoff. Benchmark
the final lensed spectra and Planck scores separately.
