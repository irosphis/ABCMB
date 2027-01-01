# Keep one physical mode in a warp throughout the ODE

[Layout](endpoint_plan.py) · [Production reader](split_model.py) ·
[Width replay](warp_cost.py) · [Rolling queue](ROUND-PIPELINE.md) ·
[Entry point](RUN.md)

## Distinguish the three batch widths

The value-only modax reader orders threads by decreasing wavenumber
and then cosmology. Its FP64 interval kernels launch 32 threads per
block on the measured T4. With 16 cosmologies a warp executes two
neighboring modes. With 32 it executes one. The reader still integrates
independent states with their own acceptance tests, switch times and
adaptive step sizes. No cosmology reads a perturbation from another row.
A chain continues only from its own retained coordinate and spectrum.

The physical stages have different memory costs. Prepare the CPU
background and thermal history in pairs with the original compiled
function. Pack 16 pairs for the perturbation calculation. The
200-mode layout launches 6,400 independent systems in each interval.
Decode that history in pairs again for the full lensed line of sight.
An FP64 history with 25 fields at 500 times now occupies 640,000,000
bytes. The angular and radial workspaces retain the two-row layout.

For rolling execution, use 64 live chains in two disjoint groups.
The Gaussian metric and origin use 320 held-out starts. Replay the
16-row derivative pilot under its own recorded metric and recompute
the curvature in the live coordinates. The six extra diagnostic
background batches of the live-gradient scheduler are unnecessary
for a frozen pilot. The original 384 distinct positions suffice.
The ABI check reads all three compiled interval images before recording
a warp per mode. The CPU analysis verifies that layout a second time.

## What the experiment isolates

For a batch of 32, consider the four physical intervals one at a time.
If trajectory $(k,b)$ uses $n_{kb}$ iterations, a simple model of
active warp cost in lane slots is

$$
 L_W = 32 \sum_{g\in G_W}\max_{(k,b)\in g} n_{kb} .
$$

$G_{16}$ is formed separately for the first and second 16-row
launches. Each group includes two wavenumbers. In $G_{32}$ every
group contains 32 cosmologies at one wavenumber. The physical work
is $\sum n_{kb}$ in both layouts when the adaptive counters agree.
The maximum need not decrease. A cosmology with a long trajectory
can delay 31 other cosmologies, and the model omits divergence within
an iteration, memory effects and overlap of independent blocks.

For a 32-row launch, `--pipeline-rounds measure` includes a paired
width check before the live sampler. It encodes each physical group
once, then calls the same three modax images with either one full
grid or two half grids. Each row carries its original time array,
initial condition and tolerance tier. The device compares every saved
history entry before discarding it. The report contains changes in
adaptive counters, padded slots, synchronized first calls and four
alternating warm pairs per group. The width check excludes the host
background, sky, score and sampler. The separate end-of-run comparison
uses the same evolution width in both scan orders.

## Run

Follow [the environment and bank instructions](RUN.md). Use
`--endpoint-rows 16` in place of the existing `--wide-endpoint`
for the former width. Existing invocations still work. A width of
32 on the earlier 200-mode grid requires the moving FP64 projection.
The [five-field variant](#five-field-endpoints) also supports 32.
Use `apply` in place of
`measure` to omit the timing controls.

~~~bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.90
python -m modax_pe.physical_run response "$WORK/warp" --install \
    --positions "$POSITIONS" --data "$DATA" --pilot-bank pilot.npz --bank-sha256 "$PIN" \
    --chains 64 --endpoint-rows 32 --pipeline-rounds measure \
    --linear-response --multiple-try --endpoint-sky spin-grouped \
    --blocks 32 --seed 472331
~~~

The selected sky combines the [exact polarization support](../projection/SPIN.md)
with the time-swept potential and [grouped Wigner sum](../projection/ANGULAR-BATCH.md).
The likelihood uses lensed spectra, Plik TTTEEE, Commander TT and the
unmodified SimAll EE table. No lensing reconstruction data enter these
runs. The kick uses the frozen physical response. Every proposed
position receives a new full physical spectrum before the MH decision.
The width experiment changes the population, pilot covariance and
random draws relative to the [earlier 32 chains](MULTIPLE-TRY.md).
Use the paired width experiment for causal timing statements.

## Full Planck result on a Tesla T4

[Matched calls and sampling record](warp-t4.json) ·
[Evaluated source](https://github.com/irosphis/ABCMB/tree/c2ecce1440626dc7b79f5f103eeaa1880cc60be8) ·
[Cosmological constraints](https://drive.google.com/file/d/1QSmtMbmXrfwF0jwIBSDUz6iqcK1FeX_v/view) ·
[CLASS comparison](https://drive.google.com/file/d/1sXgh3Cq1R1UbOzeQ2SrgKcQl3nrwkoyu/view)

The eight warm matched calls each evolved 32 physical rows. The mean
fell from **1.91910 s** for two 16-row launches to **1.54990 s** for
one 32-row launch. The median paired ratio was 1.2454. All 640 million
compared FP64 history entries, all mode statuses and all interval
counters matched exactly. The first calls, including executable setup,
cost 11.21 s and 6.78 s. The comparison excludes the thermal solve,
projection, Planck, and sampler.

The step model accounts for 26,621,292 physical trials and predicts
27,148,288 versus 26,832,512 padded slots. This 1.16% reduction alone
cannot explain the 19.24% elapsed-time saving. Launch count, work in
flight, memory traffic and control flow within steps also change.
A physical history of one wide batch uses 610.35 MiB.

### Throughput and efficiency

| Moving FP64 configuration | 32 chains | 64 chains |
| --- | ---: | ---: |
| Rounds per chain | 384 | 256 |
| Retained samples | 9,216 | 12,288 |
| Warm seconds per population round | 5.7441 | 11.1231 |
| Primary proposals/s | 5.571 | 5.754 |
| Primary acceptance | 77.34% | 80.17% |
| Foreground acceptance | 98.16% | 98.06% |
| Maximum rank split R-hat | 1.00866 | 1.00968 |
| Minimum bulk / tail ESS | 3,299 / 2,905 | 4,698 / 4,932 |
| Start through last draw, seconds | 2,722.95 | 3,424.58 |
| Minimum bulk ESS/s charging the pilot | 1.049 | 1.222 |
| Minimum tail ESS/s charging the pilot | 0.924 | 1.283 |
| Whole-board sampled peak, MiB | 5,083 | 9,185 |

A round advances every chain once. Both schedules use a fixed
pilot force, fresh physical spectra and conditional multiple-try
foreground steps. Both are charged 421.17 s for the shared derivative
bank. The larger run includes its pre-sampling width measurement.
The 512 reverse paths and the scheduling comparison occupied an
additional 525.87 s after sampling. Installation and CPU audits are
separate. Different initial populations, pilot metrics, seeds,
lengths and discard counts limit the comparison. The 3.3% gain in
warm proposals per second came with a 4,102 MiB higher sampled peak.

The wide ODE calls alone budget about 3.10 s of an 11.12 s round
using their isolated means. Even a further factor of two in this
stage would save only about 1.55 s under a simple additive model.
The estimate motivates separating the angular work from the
[history-sized Limber work](PRIMARY-REPLAY.md).

### Decision checks

Across two fixed-input comparisons of eight consecutive 64-chain
rounds, overlapping preparation across rounds gave speed ratios
1.0664 and 1.0854. All 1,024 primary and all 1,024 conditional
acceptance decisions matched across schedulers. One SimAll component
score changed. The schedulers therefore cannot be interchanged with
a promise of identical trajectories. This is a different comparison
from the identical ODE histories above.

The 64-chain run accepted 13,135 of 16,384 primary proposals.
Removing SimAll from the acceptance calculation with proposals and
uniforms fixed would have changed 3,799 decisions. No reverse path
changed its SimAll score. The maximum reverse absolute log ratio
difference was 9.15e-6 or less. Independent CPU Cobaya rescoring
checked 4,240 component vectors. Both wrappers use clipy.
The posterior mean and standard deviation of H0 were
67.316 and 0.614 km/s/Mpc on this cubic moving-grid target.
See the [interpolation comparison](../projection/MULTIPOLES.md)
for sensitivity to its discretization.

Raw archive in the owner's Drive

[Part 1 of 7](https://drive.google.com/file/d/1usH8pfLYanRWFHjGAO-BB-ttelF6AMvR/view) ·
[Part 2 of 7](https://drive.google.com/file/d/1unQAj2CRkPSY1PGTlPfaayTCIDvT3b_A/view) ·
[Part 3 of 7](https://drive.google.com/file/d/1AsvYdG95CMlcVPM70NAnx6o5pDkaCmCV/view) ·
[Part 4 of 7](https://drive.google.com/file/d/1XuB1tSycIMaiWDA_fu9sU5H11tv6XqSE/view) ·
[Part 5 of 7](https://drive.google.com/file/d/1hm-wXjfSTHI8rBa4ZWkgaBgW-0UOvZWu/view) ·
[Part 6 of 7](https://drive.google.com/file/d/1cxkZZE05KS1XTgp52B0eghxXEAy9CSPZ/view) ·
[Part 7 of 7](https://drive.google.com/file/d/1TqjliLhC4BOk_-GnRntcQ62oC3cy1H_e/view)


## Five-field endpoints

The [observer sampler](INFERENCE.md) normally launches one warp
for two adjacent wavenumbers at 16 positions. A separate option puts
32 cosmologies at the same wavenumber in each warp. For the 164-mode
grid the launch then contains 5,248 trajectories in 164 blocks of
32 threads. The four integration intervals use three compiled images.
The resource query records actual block dimensions, registers, local
storage and residency for the single-precision source kernels.

The thermal producer works in two 16-row groups per launch. The
angular contraction uses two successive groups of 16 in the same
order. Its workspace therefore scales with 16 spectra even when the
ODE launch grows. A 64-chain session supplies two independent blocks
of 32 and can overlap the host work of one with the GPU work of the
other.

~~~bash
bash research/planck/hmc/modax_pe/planck2018.sh combined164 "$INPUTS" "$WORK" \
  --chains 64 --endpoint-rows 32 --measure-width --thermal-rodas hydrogen --install
~~~

For each group of 32 the width control times one full call and two
half calls on identical encoded starts. It compares all five fields,
every per-mode status, accepted and rejected attempts, and padded
warp work. It includes preparation of the observation coefficients
on the device. It excludes the common thermal calculation, projection
and score. The recorded first calls include compilation. Four warm
pairs per group alternate execution order. The optional measurement
precedes sampling so that the metric can still adapt in the first
64 rounds. Omit `--measure-width` to skip this initial replay.
A narrower launch can be faster even if it uses more padded slots.
Timing the entire sampler is required to measure the tradeoff.


### T4 observer results at 164 modes

[Control and CSV checksums](BINARY-HMC.md#reproduce) ·
[Reduction](optics_chains.py) ·
[64-chain corner plot](https://drive.google.com/file/d/1sMeuuYXTst_FA9PL4b1yjBdtQV2uMzPR/view) ·
[CLASS overlay](https://drive.google.com/file/d/1w1s4nzJytLlRd1DrZr7K613rDwe1d0gz/view) ·
[CSV](https://drive.google.com/file/d/1DA-A8ol7krDEpZ9ynGzwLeJOmj1jxqvk/view)

The paired ODE comparison holds the cosmologies, clocks and input
buffers fixed. Two 16-row calls took 324.17 ms at the median versus
299.58 ms for one 32-row call. All eight pairs favored the wider
launch. The median paired throughput ratio was **1.082**. All 26,240,000
history elements per complete pass matched, as did every status and
step counter. There were 3,799,327 attempted steps in the two groups.
The estimated warp slots fell from 3,872,096 to 3,845,472, a reduction
of only 0.69%. Divergence alone does not explain the timing change.
The first executions took 15.35 s and 11.43 s, including compilation.

Both sampling runs used unrounded hydrogen Rodas5P, the same bank of
16 responses, 512 foreground candidates, 384 rounds and 96 discarded
rounds. A round includes one direct ABCMB sky and one foreground update
per chain. The full Plik, Commander and original SimAll scores enter
acceptance. Each population fits its own metric during the discarded
prefix. Increasing the population changes random streams and the fitted
frame, so these are two operating points. The isolated measurement
above is the test of the ODE launch width itself.

| Sample metric | 32 chains, two groups of 16 | 64 chains, two groups of 32 |
|---|---:|---:|
| Accepted / attempted | 9,881 / 12,288 | 18,742 / 24,576 |
| Foreground accepted | 12,067 | 24,146 |
| Retained draws | 9,216 | 18,432 |
| Median warm proposals/s | 37.24 | 37.54 |
| Accepted proposals/s in sampling blocks | 29.97 | 28.68 |
| Forward blocks, s | 329.69 | 653.46 |
| Program through sampling, s | 721.10 | 1,120.92 |
| Peak sampled board memory, MiB | 4,869 | 4,875 |
| Maximum rank split R-hat, 27 parameters | 1.00369 | 1.00523 |
| Minimum bulk ESS | 5,384 | 10,362 |
| Minimum tail ESS | 4,958 | 10,814 |
| Minimum bulk ESS/s in sampling blocks | 16.33 | 15.86 |
| Minimum bulk ESS/s through sampling | 7.47 | 9.24 |

The program times contain initialization and JAX compilation. The
64-chain run also includes the width measurement. They exclude the
Colab environment setup, cached CUDA prebuild, one-time pilot bank
construction, reverse audit and result transfers. The advantage per
program second at 64 chains depends on getting twice the number of
proposals for one setup. There is no measured steady-state gain in
minimum bulk ESS/s.

To examine overlap, divide the sum of all block times by the number
of 32-position equivalents, 384 or 768. The resulting cost fell from
858.56 to 850.86 ms. The portion that excluded measured producer waits
fell by 27.10 ms, but the visible wait increased by 19.40 ms. This
accounting includes optically narrow work and the other sampler
operations. It does not assign the full 27.10 ms to the perturbation
solver. Counting every producer second as an added cost would double
count work hidden behind device execution.

The [independent transition-density check](endpoint_balance.py)
reproduced all 24,576 decisions within a maximum log-ratio error
of $2.26\times10^{-13}$. The separate reverse solve had one path out
of 512 with a discrepancy above $10^{-9}$. Moving cold dark matter
by two FP64 intervals changed the Plik score by −0.002032 and the
Commander score by +0.000103. The maximum forward plus reverse log
ratio was 0.001578. The decision and the SimAll score were unchanged.
This run used the original hydrogen controller. The [binary clock
experiment](THERMAL-CLOCK.md) studies this numerical sensitivity.

The separate CPU adapter replay checked 6,288 saved skies. Its
largest absolute component discrepancy was below 6.83e-12. This
compares the JAX path with Cobaya and clipy at the same spectra.
The [CLASS overlay](https://drive.google.com/file/d/1w1s4nzJytLlRd1DrZr7K613rDwe1d0gz/view)
also changes the physical solver. The source for the GPU run is
[82476bd](https://github.com/irosphis/ABCMB/tree/82476bda971fec3d229536e041b76012e981def5).
The retained draws and plots were archived before the execution
host disconnected. Verification of the complete checkpoint archive
was still pending. Width and reversal timings above are measurements
from the original run and require a new run or those checkpoints to
reproduce.
