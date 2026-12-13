"""Isolate history writes using an inexpensive ODE and the same nested JVP layout."""

import json
import time
from pathlib import Path

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.batching import jvp_stage
from abcmb.utils.indexed_save import IndexedForwardMode


def compiled(adjoint, count, args):
    def solve(rate, initial):
        solution = dfx.diffeqsolve(
            dfx.ODETerm(lambda t, y, k: -k * y),
            dfx.Heun(scan_kind="lax"),
            t0=-1.0, t1=0.0, dt0=0.005,
            y0=initial, args=rate,
            stepsize_controller=dfx.PIDController(rtol=1e-4, atol=1e-8),
            saveat=dfx.SaveAt(ts=jnp.linspace(-1.0, 0.0, count)),
            adjoint=adjoint(),
        )
        return solution.ys, solution.stats["num_steps"]

    batched = jax.vmap(jax.vmap(solve))

    def evaluate(x, y, dx, dy):
        return jvp_stage(batched, (x, y), (dx, dy))

    return jax.jit(evaluate).lower(*args).compile()


def inputs():
    x = jnp.linspace(1.0, 6.0, 32).reshape(16, 2)
    y = jnp.ones((16, 2, 103))
    dx = jnp.linspace(0.1, 1.0, 4)[:, None, None] * x
    dy = jnp.cos(dx)[..., None] * y
    return x, y, dx, dy


def main():
    assert jax.config.x64_enabled
    args = inputs()
    report = dict(device=jax.devices()[0].device_kind, jax=jax.__version__, runs=[])
    steps = None
    for count in (125, 250, 500, 1000):
        functions = [compiled(adjoint, count, args)
                     for adjoint in (dfx.ForwardMode, IndexedForwardMode)]
        reference, candidate = jax.block_until_ready([f(*args) for f in functions])
        for a, b in zip(jax.tree.leaves(reference), jax.tree.leaves(candidate), strict=True):
            np.testing.assert_array_equal(a, b)
        if steps is None:
            steps = np.asarray(reference[0][1])
            report["step_counts"] = steps.tolist()
        np.testing.assert_array_equal(steps, reference[0][1])
        del reference, candidate
        times = [[], []]
        for i in (0, 1, 1, 0):
            start = time.perf_counter()
            jax.block_until_ready(functions[i](*args))
            times[i].append(time.perf_counter() - start)
        row = dict(times=count, standard_s=times[0], indexed_s=times[1])
        print(row, flush=True)
        report["runs"].append(row)
        Path("write_cost.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
