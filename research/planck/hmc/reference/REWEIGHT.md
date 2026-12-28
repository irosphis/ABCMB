# Paired Planck shifts from changing the endpoint solver

[Recomputation and summary](paired_posterior.py) | [Independent chain control](README.md)

Use the CPU reference environment from the control instructions. The
driver validates the ABCMB trajectory, including the saved accepts and
rejections, before sending retained physical states to Cobaya. The
four chains are sampled at the same round numbers. The first sampled
round for a 2048-round chain is 528. This skips one quarter and then
takes every 16th state. Each draw keeps all 27 coordinates, including
foreground parameters. Repeated states retain their multiplicity.
Use a fresh output directory per run.

```bash
export PYTHONPATH="$PWD/hmc"
export CLIPY_NOJAX=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python hmc/reference/paired_posterior.py --gpu "$CHAIN" --data "$PLANCK_DATA" \
    --out results/paired --first 528 --stride 16
```

The command is restartable. Existing records must have identical
coordinates and ABCMB scores. A run sees the complete blocks available
when it starts. Calling it again extends the same sequence. With only
the output argument, it summarizes the saved records. The estimator
requires at least 12 records per chain and uses a multiple of four.

For each retained draw define $d=\log L_{\rm CLASS}-\log L_{\rm ABCMB}$.
The same priors may differ by a fixed normalization, checked to
$10^{-9}$ at each draw. Normalize the ratios $w\propto \exp(d)$ so
their sample mean is one. For observable $x$ the estimated change is

$$
 \Delta=\overline{wx}-\bar{x}.
$$

The Monte Carlo error of this **paired difference** uses the long-run
variance of the centered influence series
$w(x-\overline{wx})-(x-\bar x)$, estimated with the same split-chain
positive monotone sequence used in the main analysis. Component
covariances $\operatorname{Cov}(x,d_j)$ give the linear responses to
individual likelihood changes. These need not sum to the finite change.
The reported Kish fraction is $1/\overline{w^2}$ before correcting for
autocorrelation. It describes weight concentration only.

A small shift can arise from cancellation. Poor original mixing,
unvisited tails, or extreme weights undermine this estimate.
Cross-check with independent CLASS chains, their Monte Carlo errors
and convergence diagnostics. The two endpoints share the Planck data
and related clipy implementations. The CLASS theory calculation is
independent.
