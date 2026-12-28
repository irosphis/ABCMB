"""Replay a short physical ABCMB trajectory with identical preassembled stage matrices."""

import argparse
import json
from pathlib import Path
import time

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.fixediter_kvaerno5 import FixedIterKvaerno5
from research.planck.hmc.operator.feedback import assemble, layout, reduce_columns
from research.planck.hmc.operator.feedback_step import factor

HERE = Path(__file__).resolve().parent
TAB = diffrax.Kvaerno5.tableau
STEP = 0.01
SCALE = STEP * TAB.a_diagonal[1]
SIZE = 103


def initial(pe, bg, p, k):
    def one(q, bg, params):
        start = jnp.minimum(pe.get_starting_time(q, (bg, params)), -10.)
        return (start, pe.get_rsa_switch(q, (bg, params)),
                pe.initial_conditions_one_k(q, start, (bg, params)))

    wave = jax.vmap(one, in_axes=(0, None, None))
    return jax.jit(jax.vmap(wave, in_axes=(None, 0, 0)))(k, bg, p)


def pack(a, data):
    """Arrange one early operator and its factors for the two replay backends."""
    weights = [v for pair in data.sweeps for v in pair]
    packed = jnp.concatenate((jnp.stack([a.lower, a.diagonal, a.upper]), a.response.T,
                              a.channels, jnp.stack(weights), data.inverse_diagonal[None],
                              data.response.T))
    assert packed.shape == (26, SIZE)
    return packed


def operators(pe, count, *, fields_only=False):
    indices = layout(pe)
    nodes = jnp.asarray([0., *TAB.c[:5]])

    def node(t, q, bg, params, switch):
        a = assemble(pe, t, q, switch, bg, params)
        if fields_only:
            packed = jnp.concatenate((jnp.stack([a.lower, a.diagonal, a.upper]), a.response.T,
                                      a.channels))
        else:
            packed = pack(a, factor(a, SCALE, indices))
        # The time window precedes all switches. Do not discard C silently.
        invalid = (jnp.any(a.frozen != 0.) | (t > switch) |
                   (q * bg.tau(t) >= min(pe.specs["ufa_ktau_trigger"], pe.specs["3efa_ktau_trigger"])))
        return packed, invalid

    def one(start, q, bg, params, switch):
        return jax.vmap(node, in_axes=(0, None, None, None, None))(
            start + STEP * nodes, q, bg, params, switch)

    wave = jax.vmap(one, in_axes=(0, 0, None, None, 0))
    batch = jax.vmap(wave, in_axes=(0, None, 0, 0, 0))

    @jax.jit
    def build(t0, k, bg, params, cuts):
        def step(i):
            packed, invalid = batch(t0 + STEP*i, k, bg, params, cuts)
            return packed.reshape(-1, 6, 11 if fields_only else 26, SIZE), jnp.any(invalid) | ~jnp.all(jnp.isfinite(packed))
        return jax.lax.map(step, jnp.arange(count))
    return build


def native(pe, count):
    """Fixed time grid only. Use the fork's original shared step and physical RHS."""
    solver = FixedIterKvaerno5(structure=pe.jac_structure, roll_chord=pe.roll_chord,
                              tails=pe.jac_tails, schur_tails=pe.schur_tails, implicit_jvp="shared")
    term = diffrax.ODETerm(pe.get_derivatives)

    def one(t, q, bg, params, cut, y):
        value, error, dense, defect, _ = solver.step(
            term, t, t + STEP, y, (q, bg, params, cut), jnp.zeros(()), False)
        value = eqx.error_if(value, defect != 0., "Invalid shared solve")
        return value, jnp.concatenate((value[None], error[None], dense["k"]))

    wave = jax.vmap(one, in_axes=(0, 0, None, None, 0, 0))
    batch = jax.vmap(wave, in_axes=(0, None, 0, 0, 0, 0))

    @jax.jit
    def run(t0, k, bg, params, cuts, initial):
        def advance(y, i):
            return batch(t0 + i*STEP, k, bg, params, cuts, y)
        return jax.lax.scan(advance, initial, jnp.arange(count))[1].reshape(count, -1, 9, SIZE)
    return run


def field(a, y):
    tri = a[0]*jnp.roll(y, 1) + a[1]*y + a[2]*jnp.roll(y, -1)
    return tri + a[3:7].T @ (a[7:11] @ y)


def substitute(a, rhs):
    sweeps = [(a[i], a[i+1]) for i in range(11, 21, 2)]
    z = a[21] * reduce_columns(sweeps, rhs[:, None])[:, 0]
    return z + a[22:26].T @ (a[7:11] @ z)


def one_step(y, coeff):
    slopes = [field(coeff[0], y)]
    penalty = 0.
    for i, row in enumerate(TAB.a_lower):
        a = coeff[min(i+1, 5)]
        base = y + STEP*sum(w*f for w, f in zip(row, slopes, strict=True))
        u = substitute(a, field(a, base))
        update = substitute(a, u - field(a, base + SCALE*u))
        slopes.append(u - update)
        penalty += jnp.abs(SCALE*update)
    value = base + SCALE*slopes[-1]
    error = jnp.abs(STEP*sum(w*f for w, f in zip(TAB.b_error, slopes, strict=True))) + 100.*penalty
    return value, jnp.concatenate((value[None], error[None], STEP*jnp.stack(slopes)))


@jax.jit
def replay(coeff, initial):
    return jax.lax.scan(jax.vmap(one_step), initial, coeff)[1]


def evaluate(fn, args, repeats):
    args = jax.block_until_ready(args)
    elapsed = []
    for _ in range(repeats + 1):
        begin = time.perf_counter()
        result = jax.block_until_ready(fn(*args))
        elapsed.append(time.perf_counter()-begin)
    return result, dict(first_s=elapsed[0], warm_s=elapsed[1:], median_s=float(np.median(elapsed[1:])))


def compare(candidate, reference):
    assert np.isfinite(candidate).all() and np.isfinite(reference).all()
    assert candidate.shape == reference.shape
    errors = {}
    for name, idx in [("state", 0), ("estimate", 1), ("increments", slice(2, None))]:
        diff = candidate[:, :, idx] - reference[:, :, idx]
        ref = reference[:, :, idx]
        scale = np.maximum(np.max(abs(ref), axis=-1), 1.e-100)
        errors[name] = dict(max_abs=float(np.max(abs(diff))),
                            max_relative=float(np.max(np.max(abs(diff), axis=-1)/scale)),
                            relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(ref)))
    return errors


def run(out, count, width, *, local=False):
    from boltzmann import prepare, stages

    if count < 1 or not 0 < width <= 200:
        raise ValueError("Select a positive count and between one and 200 modes")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(device=jax.devices()[0].device_kind, jax=jax.__version__, modes=width,
                  steps=count, dt=STEP, cosmologies=2)

    def record(label, values):
        report[label] = values
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(label, values, flush=True)

    x = jnp.asarray(json.loads((HERE.parent / "stage/points.json").read_text())["seed_x"])[:, :6]
    model = prepare(x, grid="sparse", indexed_saves=True, implicit_jvp="shared",
                    compact_history=True, row_major=True)
    pe = model.PE
    k = pe.k_axis_perturbations[np.linspace(0, 199, width, dtype=int)]
    _, (background, _, _) = stages(model)
    (bg, params), _, _ = jax.block_until_ready(background(x, False))
    t0, cuts, y = initial(pe, bg, params, k)
    record("starts", [float(jnp.min(t0)), float(jnp.max(t0))])
    args = t0, k, bg, params, cuts
    gpu = jax.default_backend() == "gpu"
    if local and not gpu:
        raise RuntimeError("The local factorization requires CUDA")
    repeats = 5 if gpu else 1
    build = operators(pe, count)
    (coeff, invalid), timing = evaluate(build, args, repeats)
    if np.any(invalid):
        raise ArithmeticError("Nonfinite coefficients or an approximation switch inside the segment")
    report["coefficient_MiB"] = coeff.nbytes/2**20
    record("prepare_operators", timing)
    inputs = coeff, y.reshape(-1, SIZE)
    result, timing = evaluate(replay, inputs, repeats)
    record("jax_replay", timing)
    result = np.asarray(result)
    original = native(pe, count)
    expected, timing = evaluate(original, (*args, y), repeats)
    record("native", timing)
    expected = np.asarray(expected)
    record("jax_vs_native", compare(result, expected))
    if gpu:
        from research.planck.hmc.operator.trajectory_cuda import benchmark
        fields = operators(pe, count, fields_only=True)
        (raw, bad), timing = evaluate(fields, args, 1)
        if np.any(bad):
            raise ArithmeticError("Invalid unscaled source coefficients")
        record("fields_only", timing)
        controls = dict(native=lambda: original(*args, y), jax=lambda: replay(*inputs),
                        prepare=lambda: build(*args), fields=lambda: fields(*args))
        report["field_MiB"] = raw.nbytes/2**20
        fused, direct, timing = benchmark(coeff, inputs[1], STEP, TAB, controls,
                                          fields=raw if local else None)
        record("cuda", timing)
        record("cuda_vs_jax", compare(fused, result))
        record("cuda_vs_native", compare(fused, expected))
        if local:
            record("local_vs_cuda", compare(direct, fused))
            record("local_vs_native", compare(direct, expected))
        record("peak_jax_MiB", jax.devices()[0].memory_stats()["peak_bytes_in_use"]/2**20)
    np.savez(out / "last.npz", t0=np.asarray(t0), k=np.asarray(k), initial=np.asarray(y),
             native=expected[-1], replay=result[-1], **({"cuda": fused[-1]} if gpu else {}),
             **({"local": direct[-1]} if local else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--width", type=int, default=200)
    parser.add_argument("--local", action="store_true", help="also factor each stage inside CUDA")
    opts = parser.parse_args()
    run(opts.out, opts.steps, opts.width, local=opts.local)
