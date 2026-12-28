# Four-chain Planck run with direct FP64 endpoints

[Diagnostics, timings and replay](direct-t4.json) | [Proposal and correction](../TANGENT.md) | [Physics and priors](README.md)

**Completed sampling, inadequate joint mixing.** On a Tesla T4, four
chains made 8,192 direct proposals. The six cosmological coordinates
reached a maximum split rank R-hat of 1.0147. The worst of all 27
coordinates was the SZ and CIB correlation amplitude. Its R-hat was
1.0435 and its tail ESS was only 16.5. High acceptance did not prevent
long stays near a boundary. Use these results to evaluate changes in
the sampler. The numbers below are preliminary estimates.

## Target and estimator

Each proposal used five BlackJAX velocity Verlet steps with the same
frozen second-order expansion of ABCMB spectra. The expansion and
local lowE secants generate proposals only. The initial states and the
endpoints use direct ABCMB Kvaerno5 trajectories, moving distances,
lensed spectra and the full Plik TTTEEE, Commander TT and raw SimAll
EE components. Lensing reconstruction is off. The prior on h is
uniform and 21 nuisance parameters are sampled jointly.

The first 512 of 2,048 rounds in each chain are excluded. All 6,144
remaining states are included, including rejections. SD is the sample
standard deviation. MCSE estimates the error of the sample mean. Bulk
ESS/s includes initialization and all discarded states in the session
time. This run reused a separately prepared proposal expansion.

| Parameter | Mean | SD | MCSE | R-hat | Bulk ESS | Tail ESS | Bulk ESS/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| omega_b | 0.0223396 | 0.0001490 | 0.0000027 | 1.0022 | 2953 | 4248 | 0.3480 |
| omega_c | 0.120151 | 0.001356 | 0.000026 | 1.0011 | 2672 | 4076 | 0.3149 |
| h | 0.672824 | 0.006010 | 0.000118 | 1.0016 | 2592 | 3703 | 0.3055 |
| tau | 0.054532 | 0.008350 | 0.000492 | 1.0147 | 347 | 146 | 0.0408 |
| ln(10^10 A_s) | 3.04452 | 0.01700 | 0.00090 | 1.0130 | 390 | 171 | 0.0459 |
| n_s | 0.963834 | 0.004412 | 0.000091 | 1.0026 | 2332 | 3322 | 0.2748 |

For the [fixed optical-depth bands](../AMPLITUDE.md), 193 retained
states had tau below 0.039. The four chains contributed 31, 135, 10
and 17 such states. Chain two stayed below the threshold for 74
consecutive rounds from 715 to 788. The indicator ESS was 101.2.
The conditional foreground proposal and coupled amplitude coordinate
were both disabled here.

## Cost of a four-proposal round

The mean elapsed time after excluding the first two rounds was
3.980 seconds, or 1.005 direct proposals per second. All stages were
synchronized. The proposal and correction together took about 0.0905 s,
the CPU background and transfers 0.5063 s, GPU perturbations 1.6438 s,
projection and lensing 1.7210 s, and scoring 0.0124 s. The remaining
time includes validation and data movement.

The process took 8,486.84 s, including 281.08 s of initialization and
cold rounds of 35.94 and 25.66 s. The earlier anchor construction took
260.24 s, separate from setup. The sum of these two measured costs
is 8,747.08 s. Neither number includes environment provisioning,
data download, earlier failed trials, diagnostics or plotting. Peak
memory was 2,811.8 MiB in JAX and 4,553 MiB in one-second board samples
on a 15,360 MiB Tesla T4 with driver 580.82.07. Sampling the board may
miss short spikes. Device busy percentages do not measure arithmetic
utilization.

## Replay and reproducibility

CPU replay reconstructed all 7,699 acceptances and 493 rejections
from saved terms and regenerated random numbers. Dropping the raw
SimAll difference would change 1,721 decisions at fixed proposals.
This is a local comparison. An unrestricted alternative sampler
would visit other positions. For the seed and 42 saved rounds,
172 spectra were rescored, with maximum component difference
5.01e-12 and direct lowE lookup discrepancy below 9e-14. Reversing
the audited trajectories recovered the starting positions and flipped
momenta within 5e-13. No force fallback was recorded. Replaying
a score does not independently test the physical spectrum.

Use [sampling revision d4cc131](https://github.com/irosphis/ABCMB/tree/d4cc131590f6db4b0942638e884b2c95e8477827/research/planck/hmc)
and the environment in the endpoint notes. The GPU run reused the
checked proposal coefficients from revision 66dda65 and restarted the
chain from seed. The JSON includes the digest of these coefficients.
To reproduce with the archived coefficients, run from research/planck.

~~~sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python hmc/run_tangent.py --data "$PLANCK_DATA" --out "$RUN" \
  --chains 4 --rounds 2048 --block 16 --steps 5 --dt .285 --ridge .005 \
  --order 2 --radius 1 --seed 218457 --rate 512 --audit 10 --audit-every 64 \
  --anchor-from "$ARCHIVE/raw"
~~~

Remove the anchor option to build a fresh expansion with the selected
solver. That changes the preparation timings and can change the draws.
Use the analysis scripts alongside this report on CPU.

~~~sh
export JAX_PLATFORMS=cpu
python hmc/reference/replay_tangent.py --data "$PLANCK_DATA" --gpu "$RUN" --out replay.json
python hmc/reference/diagnose.py --gpu "$RUN" --out analysis
python hmc/reference/excursions.py analysis/gpu --out analysis/excursions.json
python hmc/reference/contours.py analysis/gpu --out analysis/Planck --draft
python hmc/reference/cost.py "$RUN/summary.json" analysis/gpu.json "$GPU_CSV" \
  --pilot-summary "$PILOT/summary.json" --out analysis/performance.json
~~~

For the optional cost report provide one-second UTC nvidia-smi CSV
columns timestamp, memory.used, utilization.gpu, clocks.sm and clocks.mem
from the same session. Omit the pilot summary for a fresh expansion.
