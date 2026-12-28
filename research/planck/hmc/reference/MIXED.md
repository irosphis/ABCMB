# Four Planck chains with mixed-precision projection

[Diagnostics and audit](mixed-t4.json) · [Paired CLASS control](REPLAY.md) · [Earlier run](DIRECT.md)

This is the cooperative CUDA baseline for the modax comparison. It uses
ABCMB scalar LCDM, Planck 2018 Plik TTTEEE, Commander TT, and the raw
SimAll EE lookup. The spectra are lensed. Lensing reconstruction is off.
The prior on h is uniform. Six cosmological and 21 nuisance parameters
are free. See [physical settings and priors](README.md).

## What the sampler does

Each round produces one state per chain. Five BlackJAX velocity Verlet
steps use the same fixed local second-order spectral expansion, including
a proposal force for lowE. The [acceptance test](../TANGENT.md) evaluates
the proposed cosmology with direct ABCMB spectra and the exact original
likelihood tables. The [amplitude coordinates](../AMPLITUDE.md) and a
[conditional foreground transition](../FOREGROUND.md) are active. The
second transition reuses the retained spectra. This is a Metropolis
correction to a fixed-length proposal. Its cost does not include five
direct derivatives of the Boltzmann solution per round.

The direct solver runs aligned Rodas5P in double precision, with a
phase-dependent ceiling. It uses the specialized atomic rates. The
projection keeps the full radial support, local FP32 radial arithmetic
and a 0.125 angular grid fraction with FP32 angular arithmetic. The
reference proposal coefficients are reused from a separate FP64 run.
An exact acceptance test targets this specific numerical model. It
cannot correct discretization errors relative to another solver.

## Results

Four chains completed 4096 rounds each, with a fresh start and a
fixed proposal. Discarding 1024 states in each chain left 12,288 states.
The central interval below spans the 16th to 84th percentiles.

| Parameter | Mean | SD | Central interval | Bulk ESS | Tail ESS |
|---|---:|---:|---|---:|---:|
| omega_b | 0.0223473 | 0.0001517 | 0.022197 to 0.022498 | 6409 | 8865 |
| omega_c | 0.120095 | 0.001373 | 0.118742 to 0.121468 | 5491 | 8401 |
| h | 0.673094 | 0.006106 | 0.666948 to 0.679162 | 5508 | 8780 |
| tau | 0.054521 | 0.008010 | 0.046860 to 0.062103 | 5790 | 5876 |
| ln(10^10 A_s) | 3.04423 | 0.01636 | 3.02856 to 3.06007 | 5625 | 6104 |
| n_s | 0.964013 | 0.004425 | 0.959594 to 0.968339 | 5373 | 8202 |

Across all 27 parameters, the largest split rank R-hat was 1.00191.
The smallest bulk and tail effective sizes were 4209 and 5876.
The same figures for just the cosmological parameters were 1.00054,
5373 and 5876. The largest absolute log acceptance ratio for the main
move was 3.014, with zero fallback trajectories.

The CPU audit reproduced all 16,384 joint decisions and 16,384 foreground
decisions, with 15,153 and 14,423 acceptances respectively. It checked
300 spectra, including direct lowE bin lookups. On 74 audited rounds the
largest absolute reversibility errors in the standardized position and
momentum were 3.16e-13 and 5.55e-13. Holding proposals, initial states
and uniforms fixed and omitting SimAll would change 3651 main decisions.
This last control does not simulate a chain with a different target.

The independent comparison at 384 matched reference positions resolves
a shift in n_s. The estimated CLASS minus optimized shift is +0.0683
posterior SD with paired MCSE 0.0155 SD. Good within-model mixing cannot
validate the underlying spectra. See the [matched replays](REPLAY.md)
before using this calculation.

## Costs

A Tesla T4 session took 6167.18 seconds including 279.13 seconds of
initialization. Adding the measured cost of constructing the reused
coefficients gives 6427.42 seconds. The two initial rounds took 70.70
and 22.97 seconds. The remaining 4094 rounds averaged 1.41486 seconds
for four proposals. Per-round means are in seconds.

| Proposal | Background | Perturbations | Projection | Score | MH decision | Foreground |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0832 | 0.1707 | 0.7344 | 0.3775 | 0.0120 | 0.00037 | 0.0288 |

The minimum bulk ESS per second for the six parameters was 0.836 including
the coefficient cost. The JAX allocator peaked at 1007.83 MiB. The sampled
board maximum was 2295 MiB with a maximum sampling gap of 1.03 seconds.
These figures cover the sampler. The later spectrum and grid replays
used separate processes with higher memory peaks.

## Reproduction

The sampler revision was `d8147dcc7da85f85732d0c3654393c77bf15d04e`.
Use the [pinned environment](README.md), the original baseline data
and the HMC directory on PYTHONPATH. Run from research/planck. ANCHOR
is a directory containing anchor.npz with the SHA-256 in mixed-t4.json.
If recreating the coefficients, use the same [FP64 settings](DIRECT.md)
for that step. The coefficients are part of the private sample archive.

```bash
python -u hmc/run_tangent.py --data "$DATA" --out "$RUN" \
    --chains 4 --rounds 4096 --block 16 --steps 5 --dt .285 --ridge .005 \
    --order 2 --radius 1 --seed 952431 --rate 512 --audit 10 --audit-every 64 \
    --anchor-from "$ANCHOR" --amplitude --foreground 512 --atomic-rates \
    --ode-method rodas5p --align-events --descending --register-factors --phase-limit \
    --local-radial float32 --angle-fraction .125 --angle-precision float32 --radial-support full
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python hmc/reference/replay_tangent.py \
    --data "$DATA" --gpu "$RUN" --out audit.json
```
