"""Stage independent chain groups through one CPU producer and a bounded GPU evaluation."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import io_callback


class Ahead:
    """One queued exact background, consumed by the next requested group.

    A context belongs to one sequential sampler. An ordered callback
    starts the next group's host calculation before returning this one.
    The next callback must consume it with the same producer and bytes.
    """

    def __init__(self):
        self.pending = None
        self.pool = None
        self.counters = []
        self.endpoint = None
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

    def bind(self, callback, structs, *, endpoint=False):
        if endpoint:
            if self.endpoint is not None:
                raise ValueError("Only one endpoint producer may be bound")
            self.endpoint = callback
        clock = dict(
            calls=0,
            queued=0,
            ready=0,
            producer_s=0.0,
            visible_s=0.0,
            queued_wait_s=0.0,
            crossing=0,
            crossing_ready=0,
            crossing_producer_s=0.0,
            crossing_wait_s=0.0,
        )
        self.counters.append(clock)

        def timed(producer, x):
            start = perf_counter()
            result = producer(x)
            return result, perf_counter() - start

        def take(x, following, more, receipt, to_endpoint, first, merged=None):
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
                result, cost = timed(callback, now)
            duration = perf_counter() - start
            if bool(more) and self.enabled:
                # The callback argument belongs to JAX. The host job owns a separate buffer.
                requested = merged if bool(to_endpoint) and merged is not None else following
                next_rows = np.array(requested, order="C", copy=True)
                producer = self.endpoint if bool(to_endpoint) else callback
                if producer is None:
                    raise RuntimeError("An endpoint background was requested before binding it")
                self.pending = producer, next_rows, self.pool.submit(timed, producer, next_rows)
            clock["calls"] += 1
            clock["queued"] += int(queued)
            clock["ready"] += int(ready)
            clock["producer_s"] += cost
            clock["visible_s"] += duration
            if queued:
                clock["queued_wait_s"] += duration
                if bool(first):
                    clock["crossing"] += 1
                    clock["crossing_ready"] += int(ready)
                    clock["crossing_producer_s"] += cost
                    clock["crossing_wait_s"] += duration
            return result

        def submit(x, following, more, receipt, to_endpoint=False, first=False, *merged):
            return io_callback(
                take,
                structs,
                x,
                following,
                more,
                receipt,
                to_endpoint,
                first,
                *merged,
                ordered=True,
            )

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


def block_request(mode, index):
    """Whether block index should receive a preview from its predecessor."""
    if mode not in ("apply", "measure") or index < 0:
        raise ValueError("Invalid block look-ahead schedule")
    # Measurement order ABBA balances a linear time trend within each quartet.
    return index > 0 and (mode == "apply" or index % 4 in (1, 2))


def production_work(report):
    """Check calls across sealed blocks, excluding pilots, compilation and reverse diagnostics."""
    if "host_counters" not in report or "host" not in report["series"][0]:
        return None
    groups, steps, count = report["chain_groups"], report["steps"], report["block"]
    value_groups = report.get("value_groups", groups)
    if report.get("pilot_kicks"):
        if steps != 1 or report.get("interleave"):
            raise ValueError("A pilot orbit uses one endpoint without midpoint calls")
        steps = 0
    crossing = report.get("interleave", False)
    rounds = report.get("pipeline_rounds", False)
    if rounds and (not report.get("pilot_bank") or value_groups != 2 or not report.get("prefetch")):
        raise ValueError("Cross-round scheduling requires two endpoint groups and a bank")
    result = {"endpoint": {}, "force": {}, "prefetched_blocks": 0}
    mode = report.get("pipeline_blocks")
    if mode and not rounds:
        raise ValueError("A block preview requires a rolling two-group trajectory")
    previous = False
    for index, block in enumerate(report["series"]):
        inherited = False
        if mode:
            if (
                type(block.get("new_worker")) is not bool
                or type(block.get("send_next")) is not bool
            ):
                raise ValueError("Missing block producer state")
            if not index and not block["new_worker"]:
                raise ValueError("First block must start with an empty producer")
            inherited = previous and not block["new_worker"]
            previous = block["send_next"]
            if not block["new_worker"] and inherited != block_request(mode, index):
                raise ValueError("Inconsistent block preview")
            if previous and not block_request(mode, index + 1):
                raise ValueError("Unexpected preview at block boundary")
            result["inherited_blocks"] = result.get("inherited_blocks", 0) + int(inherited)
        # split_model binds the endpoint first. A resumed allocation may
        # independently enable or disable prefetch after its paired check.
        if report.get("pilot_bank") is not None:
            if not report.get("pilot_kicks") or len(block["host"]) != 1:
                raise ValueError("Unexpected producer in a pilot-bank run")
            value = block["host"][0]
            force = {k: 0 for k in value}
        else:
            value, force = block["host"]
        enabled = bool(value["queued"])
        if rounds and not enabled:
            raise ValueError("Cross-round background producer is idle")
        result["prefetched_blocks"] += int(enabled)
        for name, stats, calls, changes, width in (
            ("endpoint", value, 1, 1, value_groups),
            ("force", force, steps, max(0, steps - 1), groups),
        ):
            across = changes * count if crossing and enabled else 0
            if rounds and name == "endpoint":
                across = count - 1 + int(inherited)
            queued = calls * (width - 1) * count + across if enabled else 0
            if (
                stats["calls"] != calls * width * count
                or stats["crossing"] != across
                or stats["queued"] != queued
                or not (0 <= stats["crossing_ready"] <= across)
                or not (stats["crossing_ready"] <= stats["ready"] <= queued)
            ):
                raise ValueError(f"Incomplete host schedule for {name}")
            for k, v in stats.items():
                result[name][k] = result[name].get(k, 0) + v
    if previous:
        raise ValueError("A completed run must drain its final preview")
    return result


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


def live_work(report):
    """Count groups at every drift, without a second physical endpoint or an extra solve."""
    groups, width = report["chain_groups"], report["group_size"]
    steps, count = report["steps"], report["block"]
    pilot = report["prefetch_check"]
    if (
        groups not in (2, 4)
        or width != 8
        or groups * width != report["chains"]
        or not report.get("live_band")
        or report.get("pilot_bank")
        or report.get("integrator") == "split"
        or pilot["used"] != report["prefetch"]
        or pilot["used"] != (pilot["median_saving_s"] > 0.0)
        or len(pilot["pairs"]) != 4
    ):
        raise ValueError("Expected the physical live gradient scheduling pilot")

    def check(stats, drifts, enabled, *, cross=False):
        n = drifts * groups
        extra = count * (steps - 1) if enabled and cross else 0
        q = drifts * (groups - 1) + extra if enabled else 0
        if (
            stats["calls"] != n
            or stats["queued"] != q
            or not 0 <= stats["ready"] <= q
            or stats["crossing"] != extra
            or not 0 <= stats.get("crossing_ready", 0) <= extra
            or not np.isfinite(
                [stats["visible_s"], stats["producer_s"], stats["queued_wait_s"]]
            ).all()
            or not 0 <= stats["queued_wait_s"] <= stats["visible_s"]
            or stats["producer_s"] < 0
        ):
            raise ValueError("Incomplete grouped live background schedule")

    for pair in pilot["pairs"]:
        check(pair["serial"], 1, False)
        check(pair["prefetch"], 1, True)
    saved = np.median(
        [p["serial"]["elapsed_s"] - p["prefetch"]["elapsed_s"] for p in pilot["pairs"]]
    )
    if not np.isclose(saved, pilot["median_saving_s"], rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("Inconsistent paired scheduling times")
    totals = {}
    blocks = 0
    if len(report["series"]) * count != report["completed"]:
        raise ValueError("Missing production blocks")
    for b in report["series"]:
        (stats,) = b["host"]
        # A resumed job can select the other schedule after a fresh paired replay.
        enabled = bool(stats["queued"])
        if not report.get("resumed_blocks", 0) and enabled != pilot["used"]:
            raise ValueError("The producer diverged from its timing decision")
        check(stats, count * steps, enabled, cross=report.get("drift_queue", False))
        blocks += int(enabled)
        for k, v in stats.items():
            totals[k] = totals.get(k, 0) + v
    return dict(force=totals, prefetched_blocks=blocks)
