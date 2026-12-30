# Overlap thermal backgrounds between independent HMC rounds

[Execution order](round_pipeline.py) · [CPU tests](test_round_pipeline.py) ·
[Population geometry](POPULATION.md) · [Foreground update](CONDITIONAL.md)

## Why another scheduling level helps

The ordinary two-group loop supplies the background of group B while
the device computes the sky for A. By the time both skies reach the
Metropolis step, the CPU producer is idle. A dependency on accepted
states prevents it from preparing a future point in either chain.

Both groups have the same fixed metric, likelihood and derivative pilot.
They have no shared randomness or population-dependent adaptation. We can
finish A, including its foreground update, while B has a background in
flight. The next position of A is then known. Request its background
as soon as the worker returns B. Each group's accepted state, retained
sky, prior, lowE bin and force are computed by its own Markov kernel.

| GPU action | Host background requested in the same callback |
| --- | --- |
| A at round one | B at round one |
| B at round one | A at round two |
| A at round two | B at round two |
| Last B of the checkpoint block | None |

For $m$ rounds both scans need $2m$ direct endpoint groups. The standard
order prefetches $m$. The rolling order can prefetch $2m-1$. The remaining
initial wait is paid once per checkpoint block. The time gain depends on
the separate costs of staging and processing a half population. The
additional evaluation of the score and foreground operations in two
narrower groups can offset some of the saving.

## Kernel semantics

Write $P_A$ and $P_B$ for the transitions acting only on their respective
coordinate sets, including the Metropolis correction and conditional
move. Then $P_A P_B=P_B P_A$ since the target is a product over chains.
The execution order preserves every within-chain dependency. In
particular, group A cannot start its next trajectory before its
acceptance decision and conditional update. Only the random variates
are available for the full block ahead of time.

* The full chain count fixes BlackJAX's momentum and test key streams.
  The foreground key splitter also uses the full population and indexes
  the current group afterwards. The normal and rolling layouts can be
  compared from the same checkpoint and random keys.
* A scan slot holds the exact six queued physical coordinates. An
  ordered callback checks the bytes when the request is consumed.
  A failed, changed or missing request stops the run.
* Both groups are joined in the original round and chain order before
  each checkpoint. No pending work is required to restart it.
* The reverse diagnostic supplies the same raw unaccepted endpoints
  and reversed momenta. It suppresses conditional updates, as in the
  other physical kernels.

## Run

Use the [driver](RUN.md) with a trusted 16-point bank, 16 chains in
two groups of eight or 32 chains in two groups of sixteen. Add
`--linear-response` to use the position-dependent pilot.

~~~bash
python "$HMC/modax_pe/physical_run.py" response "$WORK" --seed 728391 \
  --positions "$POSITIONS" --data "$DATA" --chains 32 --wide-endpoint \
  --pilot-bank pilot.npz --bank-sha256 "$PIN" --blocks 48 \
  --pipeline-rounds measure
~~~

With `measure` the sampling and reverse diagnostics finish first.
Two additional measurements use the first and last input states of the
current allocation. Both scan orders run from each state with identical
random keys. The two orders alternate. The report checks the two key
streams, initial momenta, Metropolis decisions, foreground decisions,
physical components and counters. The measured blocks never enter a
posterior sample. Their time is outside the sampling clock and included
in the separate comparison record. Use `--pipeline-rounds apply` to
omit the control compilation and measurements. Omit the flag to retain
the ordinary within-round order.

## Moving FP64 result on one T4

[Timing and checks](population-t4.json) ·
[Sampling tree at 8231f8c](https://github.com/irosphis/ABCMB/tree/8231f8c2f32861ef9f58910297dcf881f53fd711) ·
[Corner plot](https://drive.google.com/file/d/1fWStRN5WOrxd7aXdWi2ZdEAQr3ydEnc7/view) ·
[CLASS overlay](https://drive.google.com/file/d/1hMAiXy8jC3dJCG_JR27qWB5AESY8CA4p/view)

Use the response driver above with 48 blocks, seed 728391, the frozen
[linear response](LINEAR-RESPONSE.md), ordered-combined optics and
`--pipeline-rounds measure`. All 32 chains use the full moving
double-precision target. Sixteen pilot Jacobians and the 352-row
metric remain fixed. Each HMC proposal has two inexpensive endpoint
kicks and one fresh physical solve. The additional conditional
foreground update shares the retained spectrum. No lens reconstruction
likelihood was included.

### What the scheduling change buys

Replay two complete eight-round blocks after production. One starts
at the initial state and one at the input to the final block. Use
identical random streams, preserve the number of likelihood evaluations
and reverse the order of the timing tests.

| Input | Within round | Rolling | Exposed CPU wait before → after | Throughput ratio |
| --- | ---: | ---: | ---: | ---: |
| Initial | 53.295 s | 48.682 s | 4.223 → 0.487 s | 1.0949 |
| Last block | 53.649 s | 49.024 s | 5.531 → 0.506 s | 1.0943 |

The queue reduces the part of the thermal solve on the critical path.
In production, 720 of 768 host calls were prefetched, including
336 across round boundaries. All 720 were ready when requested.
The sum of measured host production intervals was 682.53 s. The
total visible wait was 29.34 s. Adding these two clocks to elapsed
time would double count overlapping work.

All 512 HMC decisions, 512 foreground decisions and endpoint lowE
scores matched between the two layouts. There are numerical differences
between their trajectories. The largest absolute change in a proposed
log acceptance ratio was 8.94e−5. The largest change in the full
transformed state was 0.02681 and in the retained log density 0.01430.
These comparisons do not establish bitwise reproducibility, equality
over arbitrarily long trajectories, or the cause of each difference.

### Full chain

The sampling clock was 2,839.8 s through the last draw. This includes
the first block at 532.1 s and scan compilation at 63.59 s inside it.
The first prefix meeting the joint cuts and staying above them through
the end was round 368 at 2,741.7 s. The independent reverse block and
the 274.2 s scheduling comparison were outside this clock. The measured
sampling peak was 5,081 MiB. The timings exclude environment installation
and the independent CLASS pilot. The charged-rate column below adds the
original 421.17 s pilot derivative evaluation once per worker. This
accounting does not price every step of generating the CLASS input.

| Moving FP64 | Warm proposals/s | Min joint bulk ESS/s | Bulk charging pilot | Tail charging pilot |
| --- | ---: | ---: | ---: | ---: |
| 16 chains × 512 | 4.636 | 0.969 | 0.815 | 0.790 |
| 32 chains × 384 | 5.235 | 1.097 | 0.955 | 0.565 |

The populations differ in seed, metric, trajectory count and schedule.
Only the paired block measurements above isolate scheduling. Higher bulk
throughput coincided with lower tail throughput. The limiting parameter
for both 27-dimensional ESS minima in the wider run was the thermal SZ
amplitude. Across 12,288 foreground attempts, the 512-way Gaussian
batches contained 160,778 admissible candidates with a median of 12.
The first-valid kernel accepted 10,781 moves and encountered 58 empty
batches.

The HMC acceptance was 9,515 of 12,288. Holding candidates and
uniforms fixed, removing the original SimAll contribution would have
changed 3,049 decisions. The true target was used throughout. All 256
reverse paths agreed on the SimAll table. The maximum absolute reverse
position and log-ratio discrepancies were 4.45e−16 and 3.63e−6.
An independent CPU Cobaya process rescored 3,152 saved sky/parameter
combinations with per-component errors below 5.69e−12.

After a fixed discard of 96 rounds per chain, 9,216 retained rows gave
maximum split rank R-hat 1.00779 and minimum bulk and tail ESS of 3,115
and 1,844 over all 27 parameters. Across the six cosmological coordinates
the minima were 3,212 and 2,573. The raw Hubble constant was
$67.33\pm0.62$ km/s/Mpc (mean and posterior standard deviation).
The largest cosmological mean difference from the independent CLASS
chains was 2.37 pooled MCSE for the baryon density. The
[matched-state study](../reference/PHYSICAL-PAIRS.md) resolves a
numerical and physical modeling residual on an earlier set of states.
Agreement of the saved-score interfaces cannot rule out that residual.

### Held-out mean estimator

The [fixed momentum control](MOMENTUM-CONTROL.md) was evaluated on
these 32 chains without fitting the coefficient to them. Here the unit
is the ratio of the ordinary mean variance estimate to the controlled
one. The second column uses 32 independent chain means. Parentheses
give paired 95% bootstrap intervals over those chains. The third column
uses non-overlapping 32-round batches.

| Parameter | Chain ratio | Batch ratio |
| --- | ---: | ---: |
| Baryon density | 2.84 (2.04–4.31) | 3.17 |
| Cold dark matter density | 3.47 (2.62–4.37) | 3.37 |
| h | 3.53 (2.59–4.64) | 3.26 |
| Optical depth | 3.04 (1.44–6.00) | 2.05 |
| Log primordial amplitude | 2.71 (1.28–5.25) | 2.14 |
| Scalar tilt | 3.01 (2.15–4.80) | 2.94 |

The largest change relative to the paired change standard error was
2.00 for the baryon density. These ratios apply to mean estimation.
They leave the underlying sample size and posterior widths unchanged.

The complete run and independent checks are available to the owner in
the following Drive archives.

[Part 1 of 5](https://drive.google.com/file/d/11DkW1JJH8Lndz_BITFU_hShNMlY8VCkv/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1kWoBT2N0tz9255GcarwxkF2HL-APBaOT/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1jHsGXBbS39X2nr_nnxaJWKWro_Cf6G2Q/view) ·
[Part 4 of 5](https://drive.google.com/file/d/129zo4MywlSPd6JEV_sBITd8p-yOji2cb/view) ·
[Part 5 of 5](https://drive.google.com/file/d/1aoDWdmfAANNMdkgz8I6K3cWXh0npJfwA/view)

## Keep the producer busy across checkpoint writes

[Worker](run_stream.py) · [Group ordering](round_pipeline.py) ·
[Producer accounting](chain_groups.py) · [Matched timing](preview_cost.py)

A block of eight rounds in the rolling schedule used to start with one
synchronous CPU background. All 15 later groups could overlap earlier GPU
work. A 384-round run still had 48 cold requests. The next scheduling
boundary is between a sealed checkpoint and the first half population
of its successor.

Suppose group A has completed the last update of block $b$. While group
B evaluates its last proposal, A already knows its own retained state,
including any foreground move. Its next innovation is a deterministic
function of the saved counter key. Writing $R$ for the momentum refresh,
$P$ for the fixed-response drift and $D$ for physical decoding, the CPU
can start the next background at

$$
x_{A,0}^{b+1}=D_A\!\left(P_A(z_{A,\mathrm{end}}^b,R(K_{b+1})_A)\right)_{1:6}.
$$

The producer gets the first six physical coordinates only. The device
still evaluates the full Boltzmann endpoint and the original Planck
target. The checkpoint records $K_{b+1}$, before the preview draw.
The next scan regenerates this draw and the ordinary ordered callback
checks the predicted rows byte for byte. A mismatch raises an error.
A newly allocated worker discards any prediction lost with the previous
process and starts cold. No pending background is part of a checkpoint.
The final forward block and the subsequent reverse audit drain the queue.

Add `--pipeline-blocks apply` to a two-group pilot run using
`--pipeline-rounds apply`. The option is off by default.
Use `--pipeline-blocks measure` to alternate cold and prefetched
block inputs in ABBA order. Both use one compiled program with a
dynamic final request bit. The timing script discards the first
whole quartet, pairs observations within the remaining quartets and
reports the end-to-end interval between successive synchronized scans.
That interval includes the previous checkpoint write, which can contend
with background production. The producer duration overlaps the GPU and
must not be added to the interval.

~~~bash
python -m modax_pe.preview_cost CONTROL/out/stream MEASURE/out/stream preview.json
~~~

The comparison checks the saved prefix including rejected proposals,
spectra, PRNG keys, retained states and foreground decisions. A matched
prefix is a scheduling replay and must not be added to the posterior
as an independent set of chains.
