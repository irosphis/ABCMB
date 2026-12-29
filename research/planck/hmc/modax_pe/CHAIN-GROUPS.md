# Pipeline independent chain groups inside a compiled orbit

[Driver](run_split.py) · [Producer](chain_groups.py) · [Compiled tests](test_chain_groups.py) · [Host replay](group-host.json) · [Physical split kernel](SPLIT.md)

## Dependency and memory bounds

With one chain, the next kick position depends on the current force.
For two disjoint groups at the same kick, the two positions are
already known. Start the thermal history for B after producing A
and before returning the data for A. The device then integrates A
while the CPU prepares B. A scan over groups keeps only one group's
large histories, wave panels and angular workspaces live. The spectra,
forces and sampler state still scale with the total chain count.

For groups of equal size with host time $H$, transfer and device
time $G$ and $m$ groups, ideal serial time is $m(H+G)$.
With one item in flight it is $H+G+(m-1)\max(H,G)$. With two
groups one can hide at most one copy of $\min(H,G)$. The
[steady throughput](BOUNDED.md) for a long sequence of independent
inputs therefore overstates the expected gain at two groups.
The actual schedule also includes the callback and scan overhead.

## Execution and validity

* Groups have a fixed size of two, four or eight, with the same
  compiled pair-level LINX and HyRex calculation as before. Pilot
  statistics exclude the first eight rows, or the first sixteen if
  sixteen chains start from them. All common data, reference geometry,
  metric and step sizes are frozen before the first momentum draw.
* The single CPU producer uses an ordered JAX I/O callback. The next
  input is a private host copy of the physical coordinates. Consumption
  checks producer identity, shape, dtype and all input bytes. A scalar
  from the preceding spectrum ties the next transfer to its computation.
  A mismatch, an incomplete queue or a callback failure aborts the run.
* With `--prefetch` alone, look-ahead lasts only within one physical evaluation. No speculative
  next kick or next transition is started. The force and endpoint keep
  distinct producers. Flattening restores the full chain order, including
  the separate direction axis on the six spectral columns. The existing
  analytic pullback contracts these columns. There is no differentiation
  through a Python callback.
* The [split map](SPLIT.md) and its true FP64 acceptance test are unchanged.
  Momenta, decisions and stored state use the full chain axis. The
  optional raw SimAll secant only enters the kicks. No group chooses a
  step size, grid or precision from any other group's evolving state.

## Which time is measured

The plain `--chain-groups 2` mode uses a serial scan with pure
callbacks. With `--prefetch`, before any production draws, the driver
alternates synchronous and prefetched input production within **one
compiled force** on six batches from the frozen pilot. It requires
identical finite values, scores, spectra and gradients for each pair.
The overlapping schedule is retained only for a positive median paired
saving. The setting stays fixed for the scan and reverse replay.
Both arms of this comparison pay the ordered callback overhead.
The measurement isolates queueing. It excludes the target evaluation
and is separate from timing the full sampler block.

Each summary stores per-pair synchronized times and changes in the
number of submissions, ready jobs, cumulative producer time, visible
host time and waiting time for queued data. Visible work and producer
work overlap. They must not be added.

## Carrying work across kicks

With `--prefetch --interleave` the [orbit](kick_groups.py) scans the
pairs (physical evaluation, group) in time order. Immediately after a
force is available for group zero, apply its momentum update and the
same half rotations as in the [reference integrator](split_hmc.py). Its
next physical coordinates are now known. While the last group runs on
the GPU, the CPU can start group zero's next background. The final
handoff changes producer from a differentiated background to the FP64
endpoint's value-only background. Neither host result is reused at a
different position. Store the decoded input in the scan carry to
preserve its bit pattern across the queue boundary.

For two groups A and B and two kicks the schedule is

| GPU consumes | CPU may prepare |
| --- | --- |
| A, kick 1 | B, kick 1 |
| B, kick 1 | A, kick 2 |
| A, kick 2 | B, kick 2 |
| B, kick 2 | A, endpoint |
| A, endpoint | B, endpoint |
| B, endpoint | Nothing |

The GPU only needs one group's history and optical derivatives. All
chains keep their individual position, momentum and likelihood. Random
draws and the Metropolis correction stay outside this scan. The queue
is empty before every new momentum draw. There is no prediction of
future acceptances.

With $g$ groups and $s$ kicks, both schedules do $g(s+1)$ host jobs
per transition. Prefetch within each evaluation queues $(g-1)(s+1)$
jobs. Continuous prefetch queues $g(s+1)-1$. Each new handoff can
hide at most the smaller of the preceding device time and the next
host job. A queued job need not be finished at the time of use.

Block records contain counter differences. The [analysis](stream_analysis.py)
checks expected job counts and reports production-only work by producer.
`crossing` counts jobs taken by the first group of the next physical
evaluation. `crossing_wait_s` counts time waiting to retrieve them.
`crossing_producer_s` measures how long the jobs ran. The difference
estimates hidden producer time, excluding changes in GPU scheduling,
transfer and compilation. Measure total throughput separately. The
pre-run force comparison still measures only within-evaluation prefetch.

The [CPU tests](test_kick_groups.py) exercise both column and contracted
forces, a nonlinear transform, a guide, a different value-only endpoint
and discontinuous scores. For 16 chains the complete five-transition
blocks match the reference within $5\times10^{-13}$ absolute and
relative tolerances. They also check disabling host look-ahead on the
interleaved path and rejecting a missing or duplicate endpoint binding.

## Host evidence and commands

On CPU, for both value and derivative paths, the [replay](group_replay.py)
uses 48 distinct six-parameter inputs and evaluates thermal histories,
moving boundaries and perturbation coefficients. For each of three
16-row runs, it compares all 14,085,200 value-path entries or 70,427,600
joint-path entries, including the inputs. The synchronous and queued
policies with one ordered binary have identical hashes. The alternative
pure callback gives identical raw background leaves. A separately
lowered value-only coefficient array changes by up to 5.07e-13 relative
in these runs. This distinction motivates switching the policy inside
one executable. No perturbation solve or GPU speed measurement is part
of this host replay.

A second CPU test runs 16 chains with five transitions, two kicks,
and a discontinuous acceptance term in a compiled scan. Two and four
queued groups reproduce the ungrouped trajectories and acceptance
decisions. Additional tests cover incorrect order, producer, shape and
bit pattern, and switching schedules with a pending job.

```bash
export PYTHONPATH="$HMC:$HMC/..:$HMC/../../.."
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.group_replay "$WORK/positions.npz" group-host.json
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m pytest -q --import-mode=importlib "$HMC/modax_pe/test_chain_groups.py" "$HMC/modax_pe/test_kick_groups.py"
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" stream "$WORK/positions.npz" \
    --split --chains 16 --chain-groups 2 --prefetch --interleave --host-workers 2 \
    --projection shared --width 4 --bounded-sky --radial-families 2 \
    --steps 2 --dt .58 --block 8 --blocks 4
```

## Different batch sizes for kicks and acceptance

A 16-chain force group with four rows evaluates 800 physical modes.
With four dynamical directions and one tangent per lane, it launches
3,200 independent trajectories. Each lane carries the primal and its
tangent. An FP64 value-only group of the same size has only 800
trajectories. With 32 threads per block that gives 25 blocks on the T4,
which has 40 streaming multiprocessors. The launch cannot occupy all
of them at once. Doubling the number of endpoint rows gives 50 blocks.
These counts describe available work. They do not predict a speedup.

Use `--join-values` with `--chains 16 --chain-groups 4 --width 2
--prefetch --interleave`. The force scan keeps its four-row working
set. On the last kick of the last group the first two groups already
hold their actual final positions. The CPU can process those eight
positions while the GPU completes the last force. A second scan then
runs two eight-row endpoints and unpacks them in chain order. The
background still consists of the same independent pairs. The moving
FP64 projector still operates on two rows at a time. There is one
acceptance decision per chain. No future accepted state is predicted.

With the [double compiler](DOUBLE.md), `--compare-values` also reuses
the *same* cubins with the original four-row grid. Two four-row solves
and one eight-row solve start from the same encoded physical arrays.
The report keeps the synchronized timings, history differences, changed
counter counts and component scores. Both the narrow and wide controls
use the linear projection, independently of the paired radial control.
Only the configured eight-row target enters the chain. Both endpoints
of a transition use that choice, including the first transition.

The host tests run complete JIT-compiled BlackJAX blocks with a discrete
likelihood, nonlinear coordinate transform, dense metric, a nonzero
calibration response, rejected states and different kick counts.
The oracle evaluates all chain rows without queuing. A second control
disables the worker in the same compiled block. Compare the entire
states, trial coordinates, spectra, gradients, momenta and decisions.
The queue audit checks the number of callbacks and boundary handoffs
separately for the two batch sizes.
