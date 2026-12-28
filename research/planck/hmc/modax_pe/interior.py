"""An optional modax force at the internal positions of an exact-endpoint scan."""

import time
from dataclasses import asdict, replace

import jax
import jax.numpy as jnp
import numpy as np
from projection.angular import geometry
from projection.local import initial_values
from projection.options import Projection
from projection.radial import projector

from .bridge import evaluator
from .direct_hmc import value_force
from .live import evolution, settings
from .measure import save, timed
from .step_limit import describe


def prepare(solver, rows, physical, score, args, lowe):
    """Reuse the endpoint model and the large radial tables already in memory."""
    begin = time.perf_counter()
    if solver.projection != Projection() or describe()["max_step"] != 0.03:
        raise ValueError(
            "Keep the endpoint at the default FP64 projection and the matched step limit"
        )
    single = args.interior == "single"
    precision = "single" if single else "double"
    options = replace(
        settings("reduced", 512, precision=precision),
        max_directions_per_thread=1,
        lu="fp32" if single or args.interior == "factors" else "fp64",
        split_quotients=single,
    )
    projection = Projection("float32", 0.125, "float32", "full")
    ss = solver.model.SS
    samples = jax.device_put(initial_values(solver.table[0], projection.radial), solver.gpu)
    angular = geometry(ss, fraction=projection.fraction, precision=projection.angular)
    operators = (
        evolution(solver.model.PE, options),
        projector(ss, True, projection.radial, projection.support),
    )
    joint, host = evaluator(solver, rows[:, :6], operators=operators)
    force = value_force(joint, score, physical, independent=not args.no_wrapper, lowe=lowe)
    jax.block_until_ready((samples, angular))
    info = dict(
        precision=precision,
        kernel=describe(),
        options=asdict(options),
        projection=projection.options(),
        host=host,
        setup_s=time.perf_counter() - begin,
    )
    return force, (samples, angular), info


def combine(endpoint, alternative):
    """Keep the angular and radial buffers dynamic and out of the XLA constants."""

    def outer(z, root, table, angular, samples, partial):
        return endpoint(z, root, table, angular)

    def inner(z, root, table, angular, samples, partial):
        return alternative(z, root, (*table, samples), partial)

    return outer, inner


def configure(
    solver, rows, physical, score, args, report, fn, context, z, reference, compile_call, lowe
):
    alt, extra, info = prepare(solver, rows, physical, score, args, lowe)
    outer, inner = combine(fn, alt)
    context = (*context, *extra)
    call, build = compile_call(inner, (z, *context))
    observed, cost = timed(call, (z, *context), args.warm)
    if not all(np.isfinite(np.asarray(v)).all() for v in observed):
        raise ArithmeticError("Nonfinite interior benchmark")
    value, force, parts, ld, x, c = observed
    _, g, terms, det, xb, _ = reference
    np.testing.assert_allclose(x, xb, atol=1.0e-12, rtol=1.0e-12)
    np.testing.assert_allclose(ld, det, atol=1.0e-11, rtol=0)
    norm = jnp.linalg.norm(g, axis=-1)
    err = jnp.linalg.norm(force - g, axis=-1) / norm
    info.update(
        cost=cost,
        build=build,
        initial_force_relative=np.asarray(err).tolist(),
        initial_score_delta=np.asarray(parts - terms).tolist(),
    )
    if info["host"] != report["host"] or not np.isfinite(info["initial_force_relative"]).all():
        raise ArithmeticError("Check interior derivative layout")
    report["interior"] = info
    save(args.out, "interior", value=value, force=force, parts=parts, ld=ld, x=x, c=c)
    print("Interior", args.interior, cost["median_s"], info["initial_force_relative"], flush=True)
    return outer, inner, context


def verify(out, report, staged, physical, root):
    """Recompute every mixed proposal endpoint, even on a rejected trajectory.

    Also evaluate the first orbit in each block with the FP64 reference
    at all internal nodes. These calls never influence the Markov chain.
    """
    start = time.time()
    stats = []
    last = report["steps"] - 1
    for index in range(report["blocks"]):
        with np.load(out / f"block_{index:04d}.npz", allow_pickle=False) as f:
            data = {k: f[k] for k in ("position", "trial", "force", "parts", "accepted")}
        for i in range(report["block"]):
            for step in range(0 if i == 0 else last, last + 1):
                x = jnp.asarray(data["trial"][i, step])
                q = jnp.asarray(data["position"][i, step])
                got, _, dx, dld = physical(q @ root.T)
                np.testing.assert_allclose(x, got, atol=2e-10, rtol=2e-12)
                _, _, _, _, parts, gradient = staged(x)
                force = np.asarray((gradient * dx + dld) @ root)
                error = data["force"][i, step] - force
                norm = np.linalg.norm(force, axis=1)
                if (
                    not np.isfinite(force).all()
                    or not np.all(norm > 0)
                    or not np.isfinite(parts).all()
                ):
                    raise ArithmeticError("Invalid reference replay")
                stats.append(
                    dict(
                        block=index,
                        proposal=i,
                        step=step,
                        endpoint=step == last,
                        accepted=data["accepted"][i].tolist(),
                        delta_parts=(data["parts"][i, step] - np.asarray(parts)).tolist(),
                        force_rel=(np.linalg.norm(error, axis=1) / norm).tolist(),
                    )
                )
        print("FP64 orbit checks", index + 1, len(stats), flush=True)
    return dict(start=start, end=time.time(), entries=stats)
