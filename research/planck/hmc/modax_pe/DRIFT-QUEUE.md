# Overlap physical backgrounds across consecutive Verlet drifts

[Implementation](drift_queue.py) · [Ordered CPU producer](chain_groups.py) ·
[BlackJAX kernel](direct_hmc.py) · [Tests](test_drift_queue.py)

A trajectory of $L$ velocity Verlet drifts operates on $G$ independent
groups of eight chains. The group is a device storage limit. The HMC
transition is per chain. There is no shared momentum, accept bit or
trajectory-level adaptation. The direct calculation regenerates all
six spectral derivatives at every drift. Both schedules use the full
Plik, Commander and SimAll energy with the same foreground move.

For a whitened position $q$, momentum $p$ and deterministic force $F$,
one group advances by

$$
p_{1/2} = p + \tfrac{1}{2}\epsilon F(q),\quad
q' = q + \epsilon p_{1/2},\quad
p' = p_{1/2} + \tfrac{1}{2}\epsilon F(q').
$$

The CPU thermal history depends on the first six physical coordinates at
$q'$. They are known after the first kick, before evaluating $F(q')$.
Once group 0 finishes drift $j$, the position for its next thermal solve
depends only on its own completed state. While group $G-1$ evaluates
$F(q')$ for drift $j$, the CPU can therefore prepare group 0 of drift
$j+1$. This needs $G\ge 2$. One queued request uses the row bytes also
carried to the next scan iteration. The ordered callback checks shape,
type and byte equality before consuming a host result. Only the last
spectral Jacobian for each group is kept for foreground updates.

| Per proposal round with 32 chains | Grouped drifts | Continuous queue |
|---|---:|---:|
| Fresh physical solves | 96 | 96 |
| Groups evaluated | 12 | 12 |
| Requests issued ahead | 9 | 11 |
| First requests without prior submission | 3 | 1 |

These counts apply when prefetch is enabled. A queued solve may still
cause a stall. The actual exposed wait and throughput depend on host
production and GPU time. All queues drain before the Metropolis and
conditional foreground moves. No speculation crosses a rejection, a
checkpoint or a calibration update. The score contraction runs at
width eight, which can change roundoff even when the underlying inputs
are identical. The initial metric, momentum refresh, per-chain tests
and saved trajectory order remain those of the original block.

[Matched grouped HMC protocol](GROUPED-HMC.md) compares the full
physical transitions with the original and binary thermal controllers.

## Reproduction

```bash
bash research/planck/hmc/modax_pe/planck2018.sh live164 "$INPUTS" "$WORK" \
  --chains 32 --blocks 32 --passive-tau apply --shared-steps \
  --thermal-rodas hydrogen --drift-queue measure --install
```

The opt-in setting `measure` includes two paired replays after sampling
and reversal. The first block runs in baseline then queued order. The
last block reverses this order. The same starting state and key are
used for each pair. Report proposal and foreground decisions, SimAll
scores, log ratios, forces, spectra, final retained derivatives, timed
host work and the warmed complete scan time. Control compilation and
the paired diagnostic runs are additional costs. Use `apply` to skip
the two comparisons. Omitting the flag selects the original grouped
schedule with a drained queue at every drift.
