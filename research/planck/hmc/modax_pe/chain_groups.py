"""Stage independent chain groups through one CPU producer and a bounded GPU evaluation."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import io_callback


class Ahead:
    """One queued exact background, checked before use and drained within each solve.

    A context belongs to one sequential sampler. An ordered callback
    starts the next group's host calculation before returning this one.
    The next callback must consume it with the same producer and bytes.
    """

    def __init__(self):
        self.pending = None
        self.pool = None
        self.counters = []
        self.enabled = True

    def configure(self, enabled):
        """Only switch policy between complete synchronized calls."""
        jax.effects_barrier()
        if self.pending is not None or self.pool is None:
            raise RuntimeError("Cannot switch producer policy outside a drained, open service")
        self.enabled = bool(enabled)

    def totals(self):
        """Snapshot work and waiting time for all producers."""
        return {key: sum(c[key] for c in self.counters) for key in self.counters[0]}

    def __enter__(self):
        if self.pool is not None:
            raise RuntimeError("The host producer is already open")
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="abcmb-background")
        return self

    def __exit__(self, kind, exc, tb):
        pending, self.pending = self.pending, None
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pool = None
        if kind is None and pending is not None:
            raise RuntimeError("An independent background was never consumed")

    def bind(self, callback, structs):
        clock = dict(calls=0, queued=0, ready=0, producer_s=0.0, visible_s=0.0, queued_wait_s=0.0)
        self.counters.append(clock)

        def timed(x):
            start = perf_counter()
            result = callback(x)
            return result, perf_counter() - start

        def take(x, following, more, receipt):
            del receipt  # A data dependency on the preceding GPU result.
            if self.pool is None:
                raise RuntimeError("A closed background producer cannot execute")
            start = perf_counter()
            now = np.ascontiguousarray(x)
            ready = False
            queued = self.pending is not None
            if queued:
                fn, expected, future = self.pending
                self.pending = None
                if (
                    fn is not callback
                    or now.shape != expected.shape
                    or now.dtype != expected.dtype
                    or now.tobytes() != expected.tobytes()
                ):
                    raise RuntimeError("Independent chain groups arrived out of order")
                ready = future.done()
                result, cost = future.result()
            else:
                result, cost = timed(now)
            duration = perf_counter() - start
            if bool(more) and self.enabled:
                # The callback argument belongs to JAX. The host job owns a separate buffer.
                next_rows = np.array(following, order="C", copy=True)
                self.pending = callback, next_rows, self.pool.submit(timed, next_rows)
            clock["calls"] += 1
            clock["queued"] += int(queued)
            clock["ready"] += int(ready)
            clock["producer_s"] += cost
            clock["visible_s"] += duration
            if queued:
                clock["queued_wait_s"] += duration
            return result

        def submit(x, following, more, receipt):
            return io_callback(take, structs, x, following, more, receipt, ordered=True)

        return submit


def evaluate(rows, host, device, groups, *, prefetch=False, columns=False):
    """Keep wave and history buffers at one group while preserving chain order.

    device(rows, host_inputs) returns arrays with a leading chain axis.
    A spectral-Jacobian result instead has one leading physical direction
    axis, followed by the chain axis. No proposals are advanced here.
    """
    if rows.ndim != 2 or rows.shape[1] < 6 or groups < 1 or len(rows) % (2 * groups):
        raise ValueError("Expected equal groups of complete physical pairs")
    if groups == 1:
        if prefetch:
            raise ValueError("Prefetch requires independent chain groups")
        return device(rows, host(rows[:, :6]))
    lanes = rows.reshape(groups, len(rows) // groups, -1)

    def body(receipt, index):
        current = lanes[index]
        if prefetch:
            data = host(
                current[:, :6], lanes[(index + 1) % groups, :, :6], index + 1 < groups, receipt
            )
        else:
            data = host(current[:, :6])
        result = device(current, data)
        # TT at ell=2 is always part of the physical output. The callback
        # consumes the receipt only to sequence transfers and computation.
        first = jax.tree.leaves(result)[0]
        receipt = first[0, 0, 2].astype(rows.dtype)
        return receipt, result

    _, stacked = jax.lax.scan(body, jnp.zeros((), rows.dtype), jnp.arange(groups))

    def flatten(a):
        return a.reshape(len(rows), *a.shape[2:])

    if columns:
        c, jac = stacked
        if jac.shape[:3] != (groups, 6, len(rows) // groups):
            raise ValueError("Expected six physical sensitivity columns per group")
        return flatten(c), jnp.swapaxes(jac, 0, 1).reshape(6, len(rows), *jac.shape[3:])
    return jax.tree.map(flatten, stacked)


def compare_schedule(service, compiled, batches, *args):
    """Time both schedules with a single warmed executable before the chain is started.

    Both modes use the ordered callback. Keep looking ahead only when
    the median paired synchronized saving is positive. No random state
    is consumed and every pilot output must match exactly.
    """
    if len(batches) < 2 or len(batches) % 2:
        raise ValueError("An even number of pilot batches is required")
    pairs = []
    for i, rows in enumerate(batches):
        pair = {}
        reference = None
        rows = jax.block_until_ready(jnp.asarray(rows))
        for enabled in (i % 2 == 1, i % 2 == 0):
            service.configure(enabled)
            begin = service.totals()
            t = perf_counter()
            result = jax.block_until_ready(compiled(rows, *args))
            elapsed = perf_counter() - t
            work = {k: v - begin[k] for k, v in service.totals().items()}
            if service.pending is not None or work["calls"] < 2 or bool(work["queued"]) != enabled:
                raise RuntimeError("Expected complete groups from one physical solve")
            pair["prefetch" if enabled else "serial"] = dict(elapsed_s=elapsed, **work)
            data = jax.device_get(jax.tree.leaves(result))
            if reference is None:
                reference = data
            for a, b in zip(reference, data, strict=True):
                if not np.isfinite(b).all():
                    raise ArithmeticError("Nonfinite scheduling pilot")
                np.testing.assert_array_equal(a, b)
            del result
        pairs.append(pair)
    saved = float(np.median([p["serial"]["elapsed_s"] - p["prefetch"]["elapsed_s"] for p in pairs]))
    service.configure(saved > 0.0)
    return dict(pairs=pairs, median_saving_s=saved, used=service.enabled)
