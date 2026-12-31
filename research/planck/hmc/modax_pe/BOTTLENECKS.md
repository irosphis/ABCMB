# How far can a faster device take the same sampling schedule?

[32-chain results](PLANCK-CHAINS.md) · [Time accounting](physical_summary.py) · [32-chain control](BATCHED-CHAINS.md) ·
[Fresh gradients](LIVE-GRADIENTS.md) · [Device thermal trial](THERMAL-DEVICE.md) ·
[Parallel thermal output](THERMAL-SAVES.md) · [Physical saves](PHYSICAL-SAVES.md)

## Concurrency

Each cosmology supplies one thermal history to 200 wave numbers.
Each mode evolves through successive adaptive steps. Projection and
lensing consume saved physical histories. A Metropolis decision needs
the resulting full Planck score. The next proposal in that chain
depends on the decision. Other chains can advance independently.

In the [rolling schedule](ROUND-PIPELINE.md), a serial queue serves
groups of cosmologies. Two CPU threads can work concurrently on one
group as a T4 advances another. The device also runs wave numbers,
transfer integrals and, in the fresh response, derivative directions
in parallel. The per-mode steps retain their time order.

## Conditional bounds

Let $S$ be the sum of synchronized forward block durations including
the discarded prefix. $H$ counts elapsed seconds in the serialized
producer and $V$ counts visible host callback time including waits and
data handling. $H+V$ double counts some intervals. At least
$\max(0,H-V)$ seconds of producer work occurred outside callbacks.

Let $W$ be elapsed time through the last forward block, including
compilation. $P$ includes any separate derivative bank and offline
kernel builds. For `combined` and `frame` that is 421.17 s for
the physical pilot and 176.22 s for [three CUDA images](PREBUILD.md).
The setup charges model a first use. A cache hit only avoids the latter
cost when the device, environment, physical equations and flags match.
Hold producer durations, block boundaries and work outside the blocks
fixed. Even free GPU work cannot reduce a block below its serialized
production time. This gives three limits on speed ratios.

$$
 R_{\rm blocks}\le S/H,\qquad
 R_{\rm wall}\le W/(W-S+H),\qquad
 R_{\rm first}\le (W+P)/(W+P-S+H).
$$

Each measured block must drain its queue. The analysis checks block
totals and skips histories with unfinished jobs carried across block
boundaries. The wall clock excludes package installation, transfer
and independent post-run audits. Time columns below use seconds.
The three last columns are upper bounds conditional on this schedule.

| Schedule | S | H | V | W | P | Blocks | Wall | First use |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `core` | 4,793.9 | 1,681.3 | 223.3 | 5,893.8 | 0.0 | 2.851 | 2.119 | 2.119 |
| `fast` | 4,015.1 | 1,670.6 | 219.9 | 5,432.7 | 0.0 | 2.403 | 1.759 | 1.759 |
| `livepool` | 4,647.5 | 1,631.0 | 215.3 | 5,798.4 | 0.0 | 2.850 | 2.084 | 2.084 |
| `primary` | 2,235.3 | 658.9 | 27.3 | 2,716.7 | 421.2 | 3.392 | 2.383 | 2.010 |
| `pooled` | 845.0 | 656.6 | 53.0 | 1,402.5 | 421.2 | 1.287 | 1.155 | 1.115 |
| `offset` | 748.6 | 650.7 | 69.1 | 1,331.2 | 421.2 | 1.151 | 1.079 | 1.059 |
| `opacity` | 712.4 | 589.8 | 54.8 | 1,273.3 | 421.2 | 1.208 | 1.107 | 1.078 |
| `combined` | 627.6 | 335.2 | 16.1 | 1,049.5 | 597.4 | 1.872 | 1.386 | 1.216 |
| `frame` | 613.5 | 346.1 | 15.4 | 1,054.3 | 597.4 | 1.773 | 1.340 | 1.193 |

For `offset`, at least 581.56 s of producer activity lay outside
callbacks. Removing every visible callback at fixed residual cost
would improve the block rate by at most 1.102 times under that
narrower experiment. Doubling the block rate would require at least a
1.738-fold faster producer even with free device kernels. Removing
all blocks at the recorded setup cost would yield just 1.746 times
the first-use rate. Startup and the derivative bank matter here.

The [two CPU batches of eight](THERMAL-SAVES.md) and revised GPU
projection in `combined` bring $H$ down from 589.8 to 335.2 s compared
with the [opacity control](THERMAL-VALUES.md). Reducing the producer
time by 254.6 s removes only 84.8 s of active elapsed time, even with
faster projection. Most CPU work overlaps GPU work. At least 319.1 s
of the new producer still runs outside callbacks. With the observed CPU
schedule, an infinitely fast GPU could at most improve the first-use
rate by 21.6%. Improving the metric, setup or the thermal algorithm
changes the assumptions of this bound.

The fresh physical response in `fast` changes the balance. Its
fixed-host limit permits 2.40 times the active rate. Each algorithm
and scheduling change needs its own timings.

## Moving the queue

For a large population and negligible fill, a host stage of duration
$H_g$ overlapping device work $G_g$ costs at least $\max(H_g,G_g)$
per group. A device implementation which serializes that same work
with a resident stage of duration $D_g$ costs $D_g+G_g$. Concurrent
streams, fusion or changes in grouping alter this model.

The [measured device-only thermal queue](THERMAL-DEVICE.md#colab-experiment-on-the-t4) takes
0.774 s per 16 inputs, including the production of the device tables.
The hybrid variant with the original host pairs takes 0.437 s on
the same T4 host. The two-worker trial separately measured time
through host packing. It excluded transfers and device encoding. See the
[paired measurements](device_stages.py) for stage boundaries. The
faster of the two tested device-only schedules already consumes most of a
`combined` half-round (0.819 s) before any perturbation evolution.
A full device implementation would need a cheaper thermal solver or
concurrent execution with verified low interference.

The `offset` median round takes 1.948 s for two groups of sixteen.
Using the [conditional replay](PRIMARY-REPLAY.md) timing of 0.7395 s
as the device-side reference leaves about 0.235 s per group before
the 0.974 s average group budget is exhausted. The estimate omits
foreground updates, trajectory decisions and drains. A resident
sampler needs its own measurement.

With the [fitted sampler](PLANCK-CHAINS.md) the same calculation
starts from 1.598 s per round. The [time-projected device replay](../projection/ANGULAR-RESIDUAL.md)
costs 0.633 s per 16. A fully serialized GPU thermal solver would
have at most 0.166 s per group if the other stages retained that
cost and all sampler overhead vanished. The measured 0.774 s would
need to fall by a factor of at least 4.65 under those assumptions.
Even the experimental 0.532 s tapered calculation leaves only 0.267 s.
The clocks come from different allocations. These are design budgets,
not measured times for a fully resident sampler.

The CPU producer now spent 346.1 s over 768 groups, including initial
blocks. At least 330.7 s occurred outside visible callbacks.
Eliminating the entire 15.4 s of visible callbacks alone would save
at most 0.94% of the 1,651.7 s first-use budget. In contrast, the
fitted proposal raised bulk ESS by 72% at almost unchanged elapsed
time. At this batch size, reducing work per perturbation, per
projection or per effective sample has more leverage than removing
the host boundary.

## Throughput per effective sample

For $N$ transitions with effective sample size $E$, the useful rate
including setup and a fresh bank is

$$
 E/(W+P)=(E/N)\,(N/(W+P)).
$$

Changing the [foreground kernel](MULTIPLE-TRY.md) or the
[fixed metric](ACTIVE-FRAME.md) can improve the first factor without
shortening a single Boltzmann solve. Compare complete chains using
the same data, target, chain count, starts and random variates whenever
possible. Keep the moving-grid FP64 and alternate SSS quadratures
separate from conditional comparisons of different physical solvers.
