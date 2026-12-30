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
