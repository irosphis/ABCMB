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

## 32-chain acceptance test on the T4

[Sampler revision](https://github.com/irosphis/ABCMB/tree/1e8f907bc50b00a7a9bd2fe9a590362499b30152) ·
[Control with batched lensing](BATCHED-CHAINS.md) ·
[Posterior contours](https://drive.google.com/file/d/1B3LAcRUD9XcoriYrHixcboOglefoYN9L/view) ·
[CLASS overlay](https://drive.google.com/file/d/1MhgPAD94Pc4hkvWVN-qzGZv3sXH4E5W1/view)

The alternate SSS target retained its shared radial grid, quintic
primary interpolation and batched angular calculation. We used the
same pilot, 32 starts, random variates and 384 transitions per chain,
discarding the first 96. The endpoint changed to Saha panels and
four-node local opacity integration. The expansion clock was retained.
The T4 still evaluated the complete Planck endpoint at each proposal.

| Measurement | Control | Opacity cells |
| --- | ---: | ---: |
| CPU production total, s | 650.66 | 589.76 |
| Visible host callbacks, s | 69.10 | 54.85 |
| Synchronized blocks, s | 748.62 | 712.42 |
| Warm seconds per 32 proposals | 1.9481 | 1.8530 |
| Elapsed seconds through last sample | 1,331.2 | 1,273.3 |
| Warm proposals per second | 16.43 | 17.27 |
| Minimum bulk ESS/s including a fresh pilot | 1.867 | 1.963 |
| Minimum tail ESS/s including a fresh pilot | 1.638 | 1.850 |
| Peak sampled board memory, MiB | 8,967 | 8,967 |

The first two rows overlap. The sum of CPU service intervals fell
by 60.90 s and the synchronized blocks by 36.20 s across these
separate allocations. Setup, scheduling and clock variability also
differed. The one-time response bank cost was 421.17 s. The first
sustained diagnostic crossing in the new run occurred at round 376,
1,258.50 s after starting the sampler.

There were 9,504 accepted orbits and 12,074 accepted foreground
updates in 12,288 attempts. Decisions differed on 361 orbits and 84
conditional moves. The maximum shift of a posterior mean was 0.00760
control SD for the six cosmological parameters and 0.01288 SD for
all 27. H0 increased by 0.00471 ± 0.00334 km/s/Mpc, using a paired
chain standard error. The maximum rank split R-hat was 1.00818 and
the two minimum ESS values were 3,326 and 3,135. The diagnostic
precision flag is retained in the charts.

Across 256 reverse paths the maximum position discrepancy was
4.45e-16 or less and the log-ratio discrepancy was 1.46e-10 or less.
SimAll agreed in both directions. Omitting it from the recorded
decisions would change 3,106 outcomes. No endpoint required the
moving fallback. Independent Cobaya/clipy rescoring of 3,152 rows
gave a maximum component error of 6.83e-12 or less.

The raw run, commands and independently scored inputs are in the owner's archive.

[Part 1 of 5](https://drive.google.com/file/d/1rDV_9KlWd7p_nIPyaNvckA2GiDxzpkuz/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1lfDFyki89YGUJIzHnGhkNUBHmLeMF609/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1iEAfKINtj3642KMkP2aLAJvjUwys0RPD/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1ywkt0u1XT0tJrka_UXcjcNHhzvLY8iiK/view) ·
[Part 5 of 5](https://drive.google.com/file/d/10fbjmqkMJqCia-Cy48MstBG2NsTmyGq0/view)
