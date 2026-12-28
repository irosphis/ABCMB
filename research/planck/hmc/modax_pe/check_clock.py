"""Compare the modax Friedmann block and eight readers with an analytic control."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import modax
import numpy as np

from modax_pe.clock import graph, quadrature


def check(data, rtol):
    if data.shape != (5, 2, 6) or modax.precision != "double":
        raise ValueError("Use a double-precision ABCMB fixture with four directions and two rows")
    # Test the derivative at the two physical input rows. The affine lift
    # has the JVP of the true ABCMB coefficient map at the origin only.
    columns = jnp.asarray(data)
    waves = jnp.geomspace(1.0e-5, 0.001, 8)

    def lift(x):
        return columns[0] + jnp.einsum("dbi,bd->bi", columns[1:], x)

    run = graph(waves, stats=True, rtol=rtol)

    def reference(x):
        p = lift(x)
        tau = quadrature(p)
        phase = (tau - p[:, 5])[:, None] * waves[None]
        damp = -3.0 * jnp.log(tau / p[:, 5])
        return jnp.concatenate(
            [
                tau[:, None] / 1.0e4,
                jnp.cos(phase),
                jnp.sin(phase),
                jnp.broadcast_to(damp[:, None], phase.shape),
            ],
            -1,
        )

    def evaluated(x, layout):
        (bg, _, bs), (modes, ms) = run(lift(x), layout)
        if bs["loop_steps"].shape != (2,) or ms["loop_steps"].shape != (8, 2):
            raise ArithmeticError("Unexpected upstream replication")
        work = (bs["loop_steps"], ms["loop_steps"])
        state = modes[:, :, -1, :].transpose(1, 2, 0).reshape(2, 24)
        return jnp.concatenate((bg[:, -1, :] / 1.0e4, state), axis=1), work

    value = modax.by_forward_mode(lambda x, mode: evaluated(x, mode)[0], independent_rows=True)
    point = jnp.zeros((2, 4))
    out = {"rtol": rtol, "target": modax.target, "device": jax.devices()[0].device_kind}
    for name, f, exact in [
        ("value", evaluated, reference),
        ("jacobian", jax.jacrev(value), jax.jacrev(reference)),
    ]:
        fn = jax.jit(f)
        for mode in (0.0, 1.0):
            case = name if mode == 1.0 else name + "_linear"
            measure(case, fn, exact, name, mode, point, out)
    return out


def measure(case, fn, exact, name, mode, point, out):
    times = []
    for _ in range(4):
        t = time.perf_counter()
        result = jax.block_until_ready(fn(point, mode))
        times.append(time.perf_counter() - t)
    if name == "value":
        result, work = result
        out["steps_" + case] = [np.asarray(x).tolist() for x in work]
        if any(np.max(x) >= 4096 for x in work):
            raise ArithmeticError("Step limit reached")
    wanted, result = np.asarray(exact(point)), np.asarray(result)
    diff = result - wanted
    report = {
        "first_s": times[0],
        "warm_s": times[1:],
        "max_abs": float(np.max(abs(diff))),
        "relative_l2": float(np.linalg.norm(diff) / np.linalg.norm(wanted)),
    }
    if name == "jacobian":
        report["cross_row_max_abs"] = float(max(np.max(abs(result[i, :, 1 - i])) for i in range(2)))
        report["column_max_abs"] = np.max(abs(diff), axis=(0, 1, 2)).tolist()
    if name == "value":
        report["group_max_abs"] = [
            float(np.max(abs(x))) for x in np.split(diff, [1, 9, 17], axis=1)
        ]
    out[case] = report
    print(case, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rtol", type=float, default=1.0e-11)
    args = p.parse_args()
    result = check(np.load(args.data), args.rtol)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if (
        result["value"]["max_abs"] > 2.0e-6
        or result["jacobian"]["relative_l2"] > 1.0e-5
        or result["jacobian"]["cross_row_max_abs"] > 1.0e-13
    ):
        raise ArithmeticError("Check the shared block, column map or solver accuracy")
