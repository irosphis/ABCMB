# An independent integration schedule for opacity at a physical endpoint

[CPU operators](thermal_values.py) · [Replay](thermal_value_replay.py) ·
[Measured times, input identity and errors](thermal-clock-host.json) ·
[Position selection](PRIMARY-REPLAY.md) · [First-hit radiation streaming](SWITCHES.md)

The fastest physical projection uses a shared matrix and a single batch
of angular powers. On the T4 host, computing a group of 16 thermal
histories then took 0.784 s at the median. Evolution, projection and
the Planck score together took 0.739 s on the GPU. Increasing GPU batch
width alone cannot remove the resulting dependence on the CPU.

## Keep the clock in the switch condition

Write $x=\ln a$, $\mathcal H=aH$ and $\tau_c$ for the Thomson time.
The optical depth and conformal time are separate integrals,

$$
 \kappa(x)=\int_x^0 \frac{du}{\mathcal H(u)\tau_c(u)}, \qquad
 \eta(x)=\eta(x_i)+\int_{x_i}^x \frac{du}{\mathcal H(u)} .
$$

The first integrand depends on the recombination and reionization
solution. It has no dependence on earlier values of the integral.
Use four Gauss nodes in each existing opacity cell and accumulate
from the present to the past. Reuse the [panel search](SAHA.md)
for the two equilibrium prefixes, with the chemical evolution
still using HyRex. Recompute physical backgrounds for every proposal.

The radiation streaming condition includes both $k\eta>240$ and
$\tau_c/\eta>5$. ABCMB picks the first true sample from 5,000
fixed values of $x$. Even a more accurate clock can change this
discrete choice. The new endpoint preserves the original expansion
clock. Changing the opacity integral leaves $\eta$ upstream of
the new calculation. It also leaves the local $\tau_c$ upstream,
but evaluating the panel rates can still affect it via roundoff.
The comparison checks these effects on the saved physical rows.

## CPU results

We used 72 pairs (144 cosmologies) from the independent 32-chain
population, one pair per 16-position group, cycling over all chain
indices. The four methods ran in all 24 orders three times each.
Timers include the completed background and thermal history and
exclude conversion to perturbation inputs and subsequent auditing.
The hardware was an AMD EPYC 9V74 host running CPU JAX with x64.
These are independent of the Colab CPU timings.

| Calculation | Cold pair, s | Median warm pair, ms | Median paired speed ratio | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Original | 65.66 | 69.44 | 1.000 | — |
| Saha panels | 68.91 | 70.69 | 1.102 | 42 / 72 |
| Panels and opacity cells | 34.58 | 64.05 | 1.090 | 49 / 72 |
| Panels, opacity and conformal-time cells | 41.49 | 55.85 | 1.302 | 57 / 72 |

The paired speed ratio uses the original time divided by the new time
at the same input. Host variation makes this differ from a ratio of
two marginal medians. Initial calls include different cache states.

| Change vs original | Panels and opacity | Both cell integrals and panels |
| --- | ---: | ---: |
| Maximum normalized change in clock table | 0 | 1.15e−5 |
| Maximum normalized change in exp(−κ) | 3.17e−9 | 3.17e−9 |
| Maximum normalized change in coefficient table | 1.97e−13 | 1.93e−5 |
| Changed radiation streaming cut times | 0 / 28,800 | 8 / 28,800 |
| Newly activated or deactivated modes | 0 | 0 |

The error normalization is $|y-x|/(1+|x|)$ relative to the original
entry. Each changed cut moved by one interval, $10/4999$ in log scale
factor. All 144 reionization midpoints agreed. With the original
clock the initial states, transfer starts and save times also agreed
exactly. The visibility and derived recombination quantities differ
slightly. The clock experiment is confined to the CPU study here.

## Usage

The input is the same replay file as in the population-wide angular
comparison. Use the locked ABCMB environment with the Planck and HMC
modules on the Python search path.

~~~bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.thermal_value_replay \
    replay.npz thermal-clock-host.json
~~~

For a separate chain experiment use `--panel-opacity` with
`--common-grid` and the pilot-bank setup in [RUN.md](RUN.md). This
chooses the original clock, Saha panels and four-node opacity cells.
The command records a separate source, corner label and restart
contract. It applies to the evaluation of the physical acceptance
target. The force configuration remains fixed. An observation of
faster background pairs alone cannot establish faster sampling.
