"""Physical single-step microbenchmark. No cosmological likelihood is timed here."""

import json
import time
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from abcmb import species
from abcmb.main import Model
from abcmb.utils.batching import stack_batch
from abcmb.utils.fixediter_kvaerno5 import FixedIterKvaerno5, compressed_jacobian

from sample import params

OUT = Path("out")


def sync(f, *args):
    start = time.perf_counter()
    result = jax.block_until_ready(f(*args))
    return result, time.perf_counter() - start


def main():
    OUT.mkdir(exist_ok=True)
    assert jax.default_backend() == "gpu" and jax.config.x64_enabled
    points = jnp.array(
        [
            [0.02237, 0.120, 0.674, 0.0544, np.log(21.0), 0.9649],
            [0.02228, 0.121, 0.672, 0.056, np.log(21.1), 0.9661],
            [0.02244, 0.119, 0.675, 0.056, np.log(20.9), 0.9635],
            [0.02235, 0.122, 0.670, 0.050, np.log(20.7), 0.9650],
        ]
    )
    m = Model(
        user_species=(species.MassiveNeutrino,),
        lensing=True,
        l_max=2508,
        k_max=0.5,
        rsa=True,
        input_tau_reion=True,
        compress_jacobian=True,
    )
    p, *_ = stack_batch([m.add_derived_parameters(params(x)) for x in points], shard=False)
    bg, _ = m.get_BG_batched(p)
    pe = m.PE.probe_structure((bg, p), batched=True)
    bg4, p4 = bg, p
    bg, p = jax.tree.map(lambda x: x[:2], (bg4, p4))
    ks = pe.k_axis_perturbations[::6]
    n = 1 + sum(s.num_equations for s in m.species_list)
    assert (int(n), len(ks)) == (103, 101)
    # Shared physical background. Deterministic perturbations to compare the kernels.
    y = 1.0e-5 * jnp.sin(jnp.arange(n) + ks[:, None] + 0.2)
    term = diffrax.ODETerm(pe.get_derivatives)
    times = jnp.array([-9.0, -7.0, -4.0, -0.4])
    dts = jnp.array([0.001, 0.001, 0.0001, 0.00005])

    def rs(k):
        return jax.vmap(lambda b, pi: pe.get_rsa_switch(k, (b, pi)))(bg4, p4)

    sw4 = jax.jit(jax.vmap(rs))(ks)
    sw = sw4[:, :2]
    cfg = {
        "base": ("chord", False),
        "jac": ("chord", True),
        "matrix": ("matrix", True),
        "direct": ("direct", True),
    }

    def compile_one(name):
        stage, grouped = cfg[name]
        solver = FixedIterKvaerno5(
            structure=pe.jac_structure,
            roll_chord=False,
            stages=stage,
            tails=pe.jac_tails if grouped else (),
        )

        def step(t, dt, y, k, s, b, pi):
            args = k, b, pi, s
            init = solver.init(term, t, t + dt, y, args)
            value, error, _, violation, _ = solver.step(term, t, t + dt, y, args, init, False)
            return value, error, violation

        single = jax.vmap(step, in_axes=(None, None, None, None, 0, 0, 0))
        return jax.jit(jax.vmap(single, in_axes=(None, None, 0, 0, 0, None, None)))

    args = [(t, h, y, ks, sw, bg, p) for t, h in zip(times, dts)]
    report = dict(
        n=int(n),
        modes=len(ks),
        batch=2,
        device=jax.devices()[0].device_kind,
        times=times.tolist(),
        dt=dts.tolist(),
        data={},
    )

    # Independent dense derivatives at all five stage abscissae, both axis orders.
    def validate(t, h, y, k, s, b, pi):
        def errors(node):
            def fun(vec):
                return pe.get_derivatives(t + h * node, vec, (k, b, pi, s))

            J = jax.jacfwd(fun)(y)
            reduced = compressed_jacobian(fun, jnp.zeros_like(y), pe.jac_tails)
            mismatch = jnp.sum(~jnp.isclose(J, reduced, rtol=1.0e-12, atol=1.0e-12))
            rhs = fun(y)
            return jnp.array(
                [
                    mismatch,
                    jnp.max(abs(J - reduced)) / (1 + jnp.max(abs(J))),
                    jnp.max(abs(reduced @ y - rhs)) / (1 + jnp.max(abs(rhs))),
                ]
            )

        return jax.vmap(errors)(jnp.asarray(diffrax.Kvaerno5.tableau.c[:-1])).max(0)

    axis_k = (None, None, 0, 0, 0, None, None)
    axis_c = (None, None, None, None, 0, 0, 0)
    for name, func in [
        ("outer_k", jax.vmap(jax.vmap(validate, in_axes=axis_c), in_axes=axis_k)),
        (
            "outer_cosmo",
            jax.vmap(jax.vmap(validate, in_axes=axis_k), in_axes=(None, None, None, None, 1, 0, 0)),
        ),
    ]:
        check = jax.jit(func)
        diff = np.asarray([np.asarray(check(*a)) for a in args]).max(axis=(0, 1, 2))
        print(name, diff, flush=True)
        assert diff[0] == 0 and diff[1] < 1e-12 and diff[2] < 1e-12
        report[name] = diff.tolist()
    funs = {}
    ref = None
    for name in cfg:
        fn = compile_one(name)
        funs[name] = fn
        _, cold = sync(fn, *args[0])
        values, errors, guard = (np.stack(items) for items in zip(*(fn(*a) for a in args)))
        assert np.isfinite(values).all() and np.isfinite(errors).all() and guard.max() <= 1.0e-10
        if ref is None:
            ref = values
        rel = np.max(np.linalg.norm(values - ref, axis=-1) / np.linalg.norm(ref, axis=-1))
        report["data"][name] = dict(cold_s=cold, rel_l2=float(rel), samples_s=[])
        print("step", name, "cold", cold, "L2", rel, flush=True)
    for round_id in range(8):
        names = list(cfg)
        for name in names[round_id % 4 :] + names[: round_id % 4]:
            fn = funs[name]
            start = time.perf_counter()
            for _ in range(16):
                last = fn(*args[round_id % 4])
            jax.block_until_ready(last)
            report["data"][name]["samples_s"].append((time.perf_counter() - start) / 16)
    for name, d in report["data"].items():
        d["median_s"] = float(np.median(d["samples_s"]))
        print("median ms", name, d["median_s"] * 1000, flush=True)
    winner = min(("matrix", "direct"), key=lambda name: report["data"][name]["median_s"])
    report["scaling"] = {"stage": winner}
    fn = funs[winner]
    for width in [1, 2, 4]:
        b, pb = jax.tree.map(lambda x: x[:width], (bg4, p4))
        vals = (times[1], dts[1], y, ks, sw4[:, :width], b, pb)
        outputs, cold = sync(fn, *vals)
        if width == 1:
            ref1 = np.asarray(outputs[0])[:, 0]
        err = float(np.max(abs(np.asarray(outputs[0])[:, 0] - ref1)))
        assert np.isfinite(err) and np.max(np.asarray(outputs[2])) <= 1.0e-10
        repeats = []
        for i in range(8):
            start = time.perf_counter()
            for _ in range(16):
                last = fn(*vals)
            jax.block_until_ready(last)
            repeats.append((time.perf_counter() - start) / 16)
        report["scaling"][str(width)] = dict(
            first_s=cold,
            samples_s=repeats,
            median_s=float(np.median(repeats)),
            max_abs_first_diff=err,
        )
        print("scaling", winner, width, "ms", np.median(repeats) * 1000, flush=True)
    (OUT / "stages.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
