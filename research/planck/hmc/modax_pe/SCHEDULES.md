# A physical gradient per proposal and four fast kicks

[Measured schedule comparison](schedules-t4.json) · [Posterior](four-kicks-t4.json) · [Efficiency plot](https://drive.google.com/file/d/1X6N9ApJCpfl-Cp0kdUEl2J4s8tZwkVfp/view) ·
[Corner plot](https://drive.google.com/file/d/1I_nITOkRkzgzyd6GXDH9tcplY90wGluz/view) · [CLASS overlay](https://drive.google.com/file/d/1kuPw8446Sf-Nn4F924yYQqbtmEsFQEXl/view)

## Result

For the 27-coordinate full Planck target, one fresh physical derivative
evaluation per trajectory and four kicks at fixed cosmology produced
**0.292 minimum bulk ESS per second**, up from 0.195 with two separate
derivative evaluations. Each path also pays for a fresh FP64 endpoint
solve and an exact foreground MH decision. Each comparison ran once
on a separate Colab Tesla T4 with an independent seed. The increase of
about 50% in the observed minimum bulk rate is a result of these runs.

| Integrator | HMC accepted / 8192 | Warm s per 16 | Sampler wall s | Max R-hat | Min bulk | Min tail | Min bulk / wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two separate gradients | 7354 | 15.957 | 9259.92 | 1.00514 | 1808 | 2563 | 0.195 |
| One gradient, one kick | 4759 | 10.302 | 6437.91 | 1.02061 | 867 | 1306 | 0.135 |
| One gradient, four kicks | 7486 | 10.294 | 6358.17 | 1.00666 | 1859 | 1448 | 0.292 |

All samples use the [physical setup and priors](../reference/README.md),
Plik TTTEEE, Commander TT and original SimAll EE, lensed spectra and
no lensing reconstruction. Each run retained 384 of 512 rounds from
each of 16 chains. Times include sampler setup through the final
round. They exclude allocating Colab, installing dependencies, the
separately produced CLASS initialization bank, reverse checks and
postprocessing. Peak sampled board use was 9471 MiB in all three.
The one-kick run failed the 1.01 R-hat cut. Only the passing runs
contribute to our constraint tables.

The **tail** trade-off matters. The smallest tail ESS, from the thermal
SZ amplitude, decreased from 2563 to 1448, or from 0.277 to 0.228 per
wall second. The minimum cosmological tail ESS was 2600 in the new run.
The four-kick scheme is attractive for bulk estimates. The baseline
remains worth retaining for foreground tails.

## Why the change works

For the [symmetric split](TIMESCALE.md), hold the slow physical coordinates
fixed at the middle of the outer step. Their spectrum and six derivatives
can serve multiple nuisance positions. The 21 nuisance coordinates rotate
between kicks. Each kick recomputes the Planck score at the current
nuisances and contracts it with the same physical columns. This updates
all 27 momenta. The second slow half-rotation completes the proposal.
The expensive modax integrations and the projection do not run during
the four inner updates. No Taylor expansion of a spectrum is used.

The nominal integration length was 1.16 in all cases. The two-gradient
baseline takes two steps of 0.58. The one-gradient control advances the
fast block in a single step of 1.16. The split uses four increments of
0.29. The pilot files are identical. The relative metric operator
difference across runs was at most 7.42e-7 and the largest change in a
whitened origin coordinate was 3.68e-6. The matched comparison permits
1e-5 for these checks.

For a second measure, let $s_i$ be the posterior SD of parameter $i$
from the independent CLASS run and $t$ the warm time per round. We
measure movement of the six cosmological parameters using

$$
J=\frac{16}{6t}\sum_{i=1}^6
  \operatorname{mean}_{\mathrm{chains},n}
   \left(\frac{x_{n+1,i}-x_{n,i}}{s_i}\right)^2.
$$

The four-kick to baseline ratio was 1.545, with 95% bootstrap interval
[1.490, 1.599]. The single-kick to baseline ratio was 0.977
[0.947, 1.010]. These intervals resample whole chains 10,000 times
with observed timings held fixed. They measure variability of movement,
not uncertainty in minimum ESS, device timing or model error.

## Checks on the four-kick sample

* The full MH replay changed 1,638 primary decisions when the raw lowE
  term was removed while holding uniforms and proposals fixed.
* The separate 18-coordinate conditional update accepted 7,230 times,
  including 625 after a primary rejection. It retained the incumbent
  on 37 empty candidate sets.
* The 128 reverse paths had a maximum position mismatch of 5.33e-15,
  maximum log-ratio closure error of 1.04e-5 and no SimAll mismatch.
* CPU Cobaya rescored 6,256 saved input rows. Maximum component
  discrepancy was 6.14e-12. Both use clipy. This checks the interface.
* All six means were within 1.02 pooled Monte Carlo standard errors
  of independent CLASS chains. [Matched likelihood comparisons](../reference/PHYSICAL-PAIRS.md)
  address numerical differences between the physical solvers.

## Reproduction and archives

Use the [driver](RUN.md) with presets **two**, **one** and **nested**.
Here **nested** selects the nested time scales of HMC. Every run uses
HMC with an additional conditional MH update. There is no evidence
estimation or nested sampling. For the exact recorded sources, extract
all parts of each corresponding set to one directory and follow the
included source pin and commands.

* Two gradients — [Part 1](https://drive.google.com/file/d/18w3npN7LTPDXwXmXLJClnavsJqk21eS1/view) · [Part 2](https://drive.google.com/file/d/1SDsUlh-fwmFXIXZQmAtEcgd4HJkoCJlV/view) · [Part 3](https://drive.google.com/file/d/1rE_8VP0Gw2u4EVkJ6sa-JXRR_qs5ENzl/view) · [Part 4](https://drive.google.com/file/d/16VHMeYr_trpVGCeZP21EE6ixdvC0EePY/view) · [Part 5](https://drive.google.com/file/d/1aKlTsetP394OhO8wuw7Hrssms2orQDRu/view)
* One gradient — [Part 1](https://drive.google.com/file/d/1e4L1-M_FxSCBpllhHs_t0tTud6OI15io/view) · [Part 2](https://drive.google.com/file/d/1YLkhF36lZBybMbPM-qR5_5ZGQWtqNwcN/view) · [Part 3](https://drive.google.com/file/d/1zIalR8i9n729liIFd58UlVEYqs7X30tr/view) · [Part 4](https://drive.google.com/file/d/16knVczciHXaonceywP3iUR4jvGnyQ4tA/view)
* Four kicks — [Part 1](https://drive.google.com/file/d/1-_1I7nscztfkROsoZ-8Yykmf98aNmFGl/view) · [Part 2](https://drive.google.com/file/d/1EYEp9C_htcLmANghtm02KP_THpgBIwI6/view) · [Part 3](https://drive.google.com/file/d/1TQdaCDCWbho4D92iOCn6zd0OG83697qc/view) · [Part 4](https://drive.google.com/file/d/1NKZu2oVTu7rUAk2QMYFuZ_RGsuZA5VJ1/view) · [Part 5](https://drive.google.com/file/d/1ObrHocvGnK8D_18KxGGSDwDI3S7U_VY-/view) · [Part 6](https://drive.google.com/file/d/1LA_0hFqbQbkXFdEqu5EgTiK38B29Ujkh/view) · [Part 7](https://drive.google.com/file/d/1BPKnZFemBRXV5oXWBKC5Ul016hHXoEta/view)
