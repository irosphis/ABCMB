# Foreground means from unused Plik candidates

[Pool reduction](foreground_pool.py) · [Physical replay](foreground_audit.py) ·
[Summary](foreground_summary.py) · [Detailed balance](MULTIPLE-TRY.md) ·
[Physical chains](PLANCK-CHAINS.md) · [Tests](test_foreground_pool.py)

The sampler draws 512 Gaussian candidates for the 18 foreground
amplitudes per chain per round. In the fitted-metric run, 121,121
were admissible across 9,216 retained observations. One candidate
can enter the chain. All supported candidates can contribute to
a separate estimator of the conditional mean. The estimator uses
no extra Boltzmann or likelihood call. It leaves the next state,
acceptance test, raw samples and their Monte Carlo diagnostics alone.

## A symmetric estimator

Fix the sky, cosmological parameters and calibrations after the main
HMC decision. Let $X_0$ be the foreground in this state and let
$X_1,\ldots,X_m$ be all supported Gaussian candidates transformed to
physical coordinates. Condition on $m$ and on which slots are valid.
Each supported point has the same density $q$ and is independent
of the other candidates and $X_0$. The number and slot law depend
only on the fixed coordinates.

At stationarity $X_0$ has density $\pi$. If one randomly permutes
the augmented sample, the conditional probability that slot $i$
held the original state is proportional to

$$
 \pi(X_i)\prod_{j\ne i} q(X_j)
 = \frac{\pi(X_i)}{q(X_i)}\prod_{j=0}^m q(X_j).
$$

For the pinned quadratic Plik templates and priors, the only variable
factor in $\pi/q$ is the inverse Jacobian of the transformed
SZ–CIB amplitude. Thus the conditional expectation of any integrable
observable $f(X_0)$ given the unordered pool is

$$
 \widehat f =
 \frac{\sum_{i=0}^m w_i f(X_i)}{\sum_{i=0}^m w_i},
 \qquad w_i=\left(A_{\rm CIB}(X_i) A_{\rm SZ}(X_i)\right)^{-1/2}.
$$

Include the current state exactly once. For $m=0$ the estimator
returns its value. Omitting it would introduce a finite-pool ratio
bias. Conditioning on the pool reduces single-observation variance
relative to $f(X_0)$ by the law of total variance. The asymptotic
variance of a Markov average also depends on serial correlation.
The experiment estimates it separately for each statistic.

## An analytic comparison

Use $u_1=\xi\sqrt{A_{\rm CIB} A_{\rm SZ}}$ for the cross-template
amplitude with zero-based indexing. In these coordinates the Gaussian
part has mean $\mu$ and precision $H=LL^T$. Ten dust amplitudes have
unbounded Gaussian priors. Eight coordinates have finite support.
With the latter denoted by $B$, integrate the unbounded Gaussian
block. The remaining Gaussian precision is
$K=[(H^{-1})_{BB}]^{-1}$.

For each point source, the kinetic SZ amplitude and the transformed
cross amplitude, the Jacobian is independent of the coordinate
being integrated. Conditional on the other bounded coordinates
the Gaussian before truncation has

$$
 m_i=u_i-[K(u_B-\mu_B)]_i/K_{ii},\qquad s_i^2=1/K_{ii}.
$$

Use its truncated normal mean on the physical support. Transform the
cross amplitude back to $\xi$ at fixed CIB and SZ. For the ten dust
amplitudes use the ordinary Gaussian conditional mean given $u_B$.
This gives 16 analytic means. The pool estimator covers all 18.
On an empty pool use the recorded state since the historical logs
cannot recover its Gaussian center. This choice preserves the mean
because emptiness is independent of the original state given the sky
and calibrations. The foreground transition preserves the posterior
conditional on every fixed count, including zero.

## Replaying the original draws

The measured T4 and CPU chains predate the optional logging flag.
Their archives contain the proposal, its conditional log ratio,
the total Metropolis log ratio, the seed and the iteration. The
precision depends on calibrations but is independent of the sky.
Let $x$ be the original foreground and $y$ the chosen proposal,
both in linear coordinates. For the chosen slot's standard normal
$\epsilon=L^T(y-\mu)$ and $z=L^T(y-x)$, the recorded proposal term
minus the full foreground log acceptance ratio equals

$$
 \epsilon^T z-\tfrac12\|z\|^2.
$$

Regenerate the 512 normals from the original public simulation seed.
For nonempty pools the projection identifies a unique slot.
Recover $\mu=y-L^{-T}\epsilon$, then recompute support, valid count,
selection and the competing weight where available. Reject an ambiguous
match. Independently recompute the conditional mean using the full
Plik design on retained skies available in the archive.

Across the four original data sets, the largest projection residual
was below $2.0\times10^{-11}$ and the smallest second-best residual
exceeded $5.2\times10^{-6}$. The independently computed means agreed
within $2.6\times10^{-9}$ on 3,539 saved nonempty skies. All nonempty
pools agreed on the support count and selected slot. The historical
check runs separately on CPU. The live estimator uses the candidates
directly and needs no replay.

## Observed mean errors

Entries give the mean and its Monte Carlo standard error, estimated
from non-overlapping blocks of 32 retained rounds. The last column
uses independent ABCMB and CLASS errors added in quadrature. The
two estimators were investigated after inspecting the raw contrast.

| Amplitude | Estimator | Fitted metric | CLASS | Difference in MCSE |
| --- | --- | ---: | ---: | ---: |
| Point source 100 | Raw | 259.779 ± 0.315 | 261.402 ± 0.414 | −3.12 |
| Point source 100 | Analytic | 260.149 ± 0.222 | 260.718 ± 0.331 | −1.43 |
| Point source 100 | Pool | 260.167 ± 0.165 | 260.606 ± 0.219 | −1.61 |
| SZ–CIB correlation | Raw | 0.52058 ± 0.00297 | 0.53249 ± 0.00385 | −2.45 |
| SZ–CIB correlation | Analytic | 0.52167 ± 0.00280 | 0.52910 ± 0.00337 | −1.70 |
| SZ–CIB correlation | Pool | 0.52275 ± 0.00122 | 0.52513 ± 0.00154 | −1.21 |

On the fitted-metric population the ratio of raw to pooled mean
variance ranged from 3.38 to 9.24 across all 18 amplitudes with
a median of 5.49. Across block sizes 16, 32, 48 and 96 the medians
ranged from 5.30 to 5.85. The corresponding 32-round median ratios
were 5.33 on the original metric, 5.10 on the moving FP64 control
and 5.97 on the CLASS sample. These comparisons measure the
uncertainty in means. They cannot be applied to chain ESS, posterior
widths, credible intervals or cosmological parameters. The raw
point-source discrepancy remains part of the validation record.

## Use

Add `--foreground-means` to an existing `--multiple-try` command in
the [run guide](RUN.md). Each saved forward block includes
`fg_mean[round, chain, amplitude]` in the original order of the last
18 parameters. Use the same discard as the chains. The optional
field participates in the run signature. The sampler still uses
`fg_pool` for the two selection-weight diagnostics. CPU JIT tests
exercise this option inside a full retained-sky step and a rolling
split HMC scan, including restart. The hardware timings in the
[32-chain report](PLANCK-CHAINS.md) exclude this new logging option.

The historical reduction uses the original archived streams with a
fixed-seed and fixed-shape JAX replay in double precision. Supply the
three named ABCMB raw stream folders and the independent CPU
`class-hmc` folder. The compact archive includes their reduced
`moments` data and the raw retained draws.

~~~bash
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu MODAX_TARGET=cpu \
  python -m modax_pe.foreground_audit "$DATA/baseline" "$ARCHIVE/moments" \
    --frame "$FITTED/out/stream" --reference "$REFERENCE/class-hmc" \
    --combined "$COMBINED/out/stream" --primary "$PRIMARY/out/stream"
python -m modax_pe.foreground_summary "$ARCHIVE" foreground-means.csv
~~~

The formulas rely on the checked transformed Plik model and the
recorded priors. A new foreground component, non-Gaussian sky
likelihood or state-dependent proposal needs its own ratio and support
derivation before using this estimator.
