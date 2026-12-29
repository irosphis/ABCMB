"""Overlap a single CPU producer with independent batches of physical Planck evaluations."""

import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

from .stream import pack


def stream(rows, prepare, consume, *, overlap):
    """One pending background, ordered results and explicit startup and drain costs."""
    if not len(rows):
        raise ValueError("Empty pipeline")

    def ready(row):
        started = time.perf_counter()
        result = prepare(row)
        return result, started, time.perf_counter()

    start = time.perf_counter()
    last = start
    records = []
    values = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(ready, rows[0])
        for i, row in enumerate(rows):
            host, beg, end = future.result()
            if overlap and i + 1 < len(rows):
                future = worker.submit(ready, rows[i + 1])
            gpu = time.perf_counter()
            output, cost = consume(row, host)
            finish = time.perf_counter()
            if not overlap and i + 1 < len(rows):
                future = worker.submit(ready, rows[i + 1])
            records.append(
                dict(
                    host_s=end - beg,
                    wait_s=gpu - last,
                    device_s=finish - gpu,
                    interval_s=finish - last,
                    host_begin=beg - start,
                    host_end=end - start,
                    gpu_begin=gpu - start,
                    gpu_end=finish - start,
                    **cost,
                )
            )
            last = finish
            values.append(output)
    return values, dict(wall_s=time.perf_counter() - start, records=records)


def prepare_pairs(unpack, encode):
    """Preserve pair-wise background shape and combine the mode solves after encoding."""

    @jax.jit
    def stage(buffers):
        z, dz, dp = unpack(buffers)
        physical = jax.lax.map(lambda a: encode(*a), (z, dz))
        flat = jax.tree.map(lambda v: v.reshape(-1, *v.shape[2:]), z)
        return jax.tree.map(pack, physical), (flat, jax.tree.map(pack, dz), jax.tree.map(pack, dp))

    return stage


def geometry(ss, z, saves):
    """Extract reference distances and weights without a perturbation solve."""
    from projection.channels import measure

    def grid(t, bg, p):
        return bg.tau0 - bg.tau(t[:-1]), measure(ss, t, bg.aH(t[:-1], p))

    return jax.jit(jax.vmap(grid))(saves[0], *z)


def projection(decode, project, width):
    """Limit live angular storage. Adjacent rows share the radial operator."""

    @jax.jit
    def stage(history, times, background, static_arrays, rows=None):
        n = history.shape[1]
        if n % width:
            raise ValueError("Projection width must divide the batch")
        cache, angular, small = static_arrays

        def group(i):
            def one(x):
                return jax.lax.dynamic_slice_in_dim(x, i, width, axis=0)

            def many(x):
                return jax.lax.dynamic_slice_in_dim(x, i, width, axis=1)

            z, dz, dp = background
            sub = jax.tree.map(one, z)
            dots = jax.tree.map(many, dz)
            par = jax.tree.map(many, dp)
            pt, dpt = decode(many(history), many(times), sub, dots)
            if rows is not None:
                return project(cache, sub, dots, par, pt, dpt, angular, small, one(rows))
            return project(cache, sub, dots, par, pt, dpt, angular, small)

        if n == width:
            return group(0)
        result = jax.lax.map(group, jnp.arange(0, n, width))
        if rows is not None:
            return jax.tree.map(lambda v: v.reshape(n, *v.shape[2:]), result)
        c, jac = result
        columns = (
            None if jac is None else jac.swapaxes(0, 1).reshape(jac.shape[1], n, *jac.shape[3:])
        )
        return c.reshape(n, *c.shape[2:]), columns

    return stage


def host_plan(physical, k, groups, rate):
    """Compute the dispatch plan from one pilot. The applied windows check coverage for every row."""
    from . import events, windows

    t, start, cut, _, saves = physical
    bounds, valid = events.boundaries(
        events.nodes(t, rate), k[::-1], start[:, :, ::-1], cut[:, :, ::-1], rate
    )
    if not bool(jnp.all(valid)):
        raise ValueError("Invalid switch pilot")
    edges = np.stack([np.asarray(x[0]) for x in bounds])
    return windows.plan(edges, np.asarray(saves[0]), groups=groups)


def inspect(physical, k, plan, rate):
    """Count physical outputs and fallback incidence. Called outside the device timer."""
    from . import events, windows

    t, start, cut, _, saves = physical
    bounds, _ = events.boundaries(
        events.nodes(t, rate), k[::-1], start[:, :, ::-1], cut[:, :, ::-1], rate
    )
    edges = jnp.stack([v[0] for v in bounds])
    work = windows.counts(edges, saves[0])
    fallback = []
    for phase, caps in enumerate(plan):
        maximum = work[phase].reshape(work.shape[1], len(caps), -1).max(axis=(0, 2))
        fallback.append(jnp.any(maximum > jnp.asarray(caps)))
    return jnp.sum(work, axis=(1, 2)), jnp.asarray(fallback)
