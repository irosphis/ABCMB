"""Keep the next independent background in flight across round boundaries."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from blackjax.mcmc.integrators import IntegratorState
from dynamics import refresh

from .direct_hmc import complete
from .pilot_kicks import finish, fixed_pullback, propose, refreshed, scored


class Pending(NamedTuple):
    """One group whose candidate is known but whose MH decision is outstanding."""

    offset: jax.Array
    start: IntegratorState
    parts: jax.Array
    retained: jax.Array
    iteration: jax.Array
    keys: jax.Array
    diagnostic: jax.Array
    position: jax.Array
    momentum: jax.Array
    rows: jax.Array


def block(count, shift, origin, decode, score, lowe, after, template, center, value):
    """Alternate two groups. Each group depends only on its own preceding decision.

    The advance function still receives a conventional complete-population
    checkpoint. With an explicit continuation bit, one deterministic
    preview may cross the checkpoint. It never enters the chain state.
    """
    n = len(shift)
    if n % 4 or n < 4 or origin.shape != shift.shape or count < 1:
        raise ValueError("Expected two equal groups, complete physical pairs and a nonempty block")
    width = n // 2

    def select(x, offset):
        return jax.lax.dynamic_slice_in_dim(x, offset, width)

    def run(state, dt, root, table, continue_block=None, frame=None, *, launches=None):
        if len(state) != 7 or state[1].shape != shift.shape:
            raise ValueError("Expected a retained sky and foreground iteration counter")

        def draws(key, _):
            # The blanket random draw is state-independent. Use the same
            # chain split and the same next key as the original full round.
            nxt, keys, fresh = refresh(key, *state[1:4])
            return nxt, (nxt, keys, fresh.momentum)

        # A new group depends only on its own previous decision. Preview
        # its first innovation from the next block's start key. Checkpoint
        # that key itself so a restart regenerates the same innovation.
        preview = continue_block is not None
        key, (keys, tests, momenta) = jax.lax.scan(
            draws, state[0], None, length=count + int(preview)
        )
        if preview:
            key = keys[count - 1]

        def ready(values, offset, r):
            z, lp, g, parts, c, iteration = values
            # The terminal slots always supply the complete checkpoint.
            # Only the optional CPU preview reads their proposed rows.
            i = jnp.minimum(r, count - 1)
            start = IntegratorState(z, select(momenta[r if preview else i], offset), lp, g)
            diagnostic = jnp.asarray(False)
            if launches is not None:
                flags, begins, terms = launches
                diagnostic = flags[i] & (r < count)
                start, parts = jax.tree.map(
                    lambda a, b: jnp.where(diagnostic, select(b[i], offset), a),
                    (start, parts),
                    (begins, terms),
                )
            y, p = propose(start, select(origin, offset), dt, frame)
            x = decode(y @ root.T + select(shift, offset))[0]
            return Pending(
                offset,
                start,
                parts,
                c,
                iteration,
                select(tests[i], offset),
                diagnostic,
                y,
                p,
                x[:, :6],
            )

        def first(off):
            offset = jnp.asarray(off, dtype=jnp.int32)
            arrays = jax.tree.map(lambda a: select(a, offset), state[1:6])
            return ready((*arrays, state[6]), offset, 0)

        def step(slots, index):
            current, following, receipt = slots
            offset = current.offset
            # Holding the requested rows in the carry ensures byte-identical
            # keys for the producer and consumer, even under XLA fusion.
            more = index + 1 < 2 * count
            if preview:
                more = more | continue_block
            queue = following.rows, more, receipt, False, offset == 0
            projection = value(current.rows, table, queue=queue)
            physical_shift = select(shift, offset)

            def physical(q):
                return decode(q + physical_shift)

            kick = fixed_pullback(physical, score, lowe, center=center)
            projected = scored(kick, current.position, root, projection, template)
            end, history = finish(
                current.position, current.momentum, select(origin, offset), dt, projected, frame
            )
            update = refreshed(partial(after, group_offset=offset), kick, template)
            r = index // 2
            new, trace = complete(
                keys[r],
                current.keys,
                current.start,
                end,
                history,
                current.parts,
                root,
                update,
                (current.retained, current.iteration),
                current.diagnostic,
            )
            incoming = ready(new[1:], offset, r + 1)
            return (following, incoming, history["c"][0, 0, 0, 2]), (history, trace)

        slots = first(0), first(width), jnp.zeros((), shift.dtype)
        (a, b, _), (history, trace) = jax.lax.scan(
            step, slots, jnp.arange(2 * count, dtype=jnp.int32)
        )

        def retained(group):
            s = group.start
            return s.position, s.logdensity, s.logdensity_grad, group.parts, group.retained

        carry = jax.tree.map(
            lambda left, right: jnp.concatenate((left, right)), retained(a), retained(b)
        )
        path = jax.tree.map(lambda t: t.reshape(count, 1, n, *t.shape[3:]), history)
        stats = jax.tree.map(lambda t: t.reshape(count, n, *t.shape[2:]), trace)
        return (key, *carry, a.iteration), dict(**path, **stats)

    return run


def differences(reference, candidate):
    """Treat decisions and PRNG streams separately from floating point roundoff."""
    import numpy as np

    if jax.tree.structure(reference) != jax.tree.structure(candidate):
        raise ValueError("The two scan layouts returned different records")
    ref, base = jax.device_get(reference)
    got, trial = jax.device_get(candidate)
    if not np.array_equal(ref[0], got[0]) or not np.array_equal(base["keys"], trial["keys"]):
        raise RuntimeError("The key stream changed")
    if not np.array_equal(base["p0"], trial["p0"]):
        raise ArithmeticError("The initial momentum stream changed")
    for x, y in zip(jax.tree.leaves((ref, base)), jax.tree.leaves((got, trial)), strict=True):
        if (
            x.shape != y.shape
            or x.dtype != y.dtype
            or not (np.isfinite(x).all() and np.isfinite(y).all())
        ):
            raise ArithmeticError("Nonfinite or inconsistent scan outputs")
    if not base["fg_valid"].all() or not trial["fg_valid"].all():
        raise ArithmeticError("A foreground consistency check failed")

    def delta(k):
        return float(np.max(abs(trial[k] - base[k])))

    return dict(
        decisions=int(base["accepted"].size),
        changed_hmc=int(np.count_nonzero(base["accepted"] != trial["accepted"])),
        changed_foreground=int(np.count_nonzero(base["fg_accept"] != trial["fg_accept"])),
        changed_lowe=int(np.count_nonzero(base["parts"][..., 2] != trial["parts"][..., 2])),
        absolute={
            k: delta(k)
            for k in (
                "trial",
                "z",
                "p1",
                "force",
                "delta",
                "parts",
                "c",
                "fg_raw",
                "fg_force",
                "logp",
            )
        },
    )


def queue_counts(count, enabled, drift=None):
    """Return total, prefetched, and boundary-crossing thermal solves per block."""
    if drift is None:
        return 2 * count, (2 * count - 1 if enabled else count), (count - 1 if enabled else 0)
    groups, steps, producer = drift
    if groups < 2 or steps < 2 or count < 1:
        raise ValueError("Cross-drift overlap requires complete groups and two or more drifts")
    crossings = count * (steps - 1) if enabled and producer else 0
    queued = count * steps * (groups - 1) + crossings if producer else 0
    return count * steps * groups, queued, crossings


def compare(runner, control, count, first, last, dt, context, compile_call, clocks, *, drift=None):
    """Compare the two schedules after production. No probe advances a chain."""
    import time
    from .roundtrip import instrument
    from .measure import measured

    start = time.time()
    original, _ = instrument(control, first, count)
    called, setup = compile_call(original, (first, dt, *context))
    report = dict(start=start, control_build=setup, pairs=[])
    baseline = "rounds" if drift is None else "drifts"
    paths = {baseline: called, "pipeline": runner}
    for state, order in [(first, (baseline, "pipeline")), (last, ("pipeline", baseline))]:
        raw = {}
        timings = {}
        for name in order:
            before = dict(clocks[0])
            raw[name], s = measured(paths[name], state, dt, *context)
            host = {k: v - before[k] for k, v in clocks[0].items()}
            if (host["calls"], host["queued"], host["crossing"]) != queue_counts(
                count, name == "pipeline", drift
            ):
                raise RuntimeError("Incorrect number of host queue operations")
            timings[name] = dict(seconds=s, host=host)
        changes = differences(raw[baseline], raw["pipeline"])
        speed = timings[baseline]["seconds"] / timings["pipeline"]["seconds"]
        if drift is not None:
            a, b = jax.device_get((raw[baseline][0][7], raw["pipeline"][0][7]))
            changes["absolute"]["retained_columns"] = float(abs(a - b).max())
        report["pairs"].append(
            dict(order=order, timings=timings, differences=changes, speedup=speed)
        )
        print("Scheduling", order, round(speed, 4), changes["changed_hmc"], flush=True)
    report["end"] = time.time()
    return report
