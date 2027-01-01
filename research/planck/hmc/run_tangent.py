"""Batched fixed-force BlackJAX proposals corrected by one direct solve per chain."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import blackjax
import jax
import jax.numpy as jnp
import numpy as np

from dynamics import amplitude_coordinates, coordinates, precondition
from endpoint import Endpoint, timed
from lowe_force import LowEForce
from projection.options import Projection
from research.planck.hmc.operator.device.options import Evolution
from score import make_force, pullback
from tangent import Taylor, anchor, correct, dynamics
from target import build_target

HERE = Path(__file__).resolve().parent
VERSION = 1


def save(path, **kwargs):
    items = jax.device_get(kwargs)
    bad = [k for k, v in items.items() if not np.isfinite(v).all()]
    if bad:
        raise ArithmeticError(f"Nonfinite {bad} in {path}")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **items)
    tmp.replace(path)


def coefficients(solver, center, scale, encode, decode, lowe, score, cfg, store):
    x = jnp.broadcast_to(jnp.asarray(center), (2, len(center)))
    q = jnp.asarray(encode(x))
    c, j, counts, timing = solver.compute(x[:, :6], True)
    stats = [timing]
    trials = [counts]
    print("Reference", timing, flush=True)
    sides = None
    radius = cfg["radius"]
    if cfg["order"] == 2:
        derivatives = []
        for i in range(6):
            points = x[:, :6].at[:, i].add(jnp.array([1., -1.])*radius*scale[i])
            _, jac, counts, timing = solver.compute(points, True)
            derivatives.append(jac.swapaxes(0, 1))
            stats.append(timing)
            trials.append(counts)
            print("Spectral curvature", i, timing, flush=True)
        sides = jnp.stack(derivatives)
    local = anchor(center, scale, c[0], j[:, 0], sides, radius)
    root, eig = precondition(q, c, j, decode, make_force(score), pullback,
                             lowe=lowe, ridge=cfg["ridge"])
    payload = {k: a for k, a in local._asdict().items() if a is not None}
    save(store, **payload, root=root, eig=eig, timings=stats, trials=trials)
    return local, jnp.asarray(root)


def recover(path):
    with np.load(path) as archive:
        local = Taylor(*(jnp.asarray(archive[k]) if k in archive else None
                         for k in Taylor._fields))
        return local, jnp.asarray(archive["root"])


def read_anchor(folder, cfg):
    """Reuse only a fixed proposal expansion. Always solve each initial state again."""
    original = json.loads((folder/"summary.json").read_text())
    for k in ("version", "names", "center", "scale", "order", "radius", "ridge"):
        if original["config"][k] != cfg[k]:
            raise ValueError(f"Inconsistent reference coefficient option {k}")
    payload = (folder/"anchor.npz").read_bytes()
    if hashlib.sha256(payload).hexdigest() != original["anchor_sha256"]:
        raise ValueError("Reference coefficients failed their digest check")
    return payload


def main(args):
    before = time.perf_counter()
    if args.reference_python is None:
        return run(args, before)
    from reference.class_endpoint import ClassEndpoint
    if jax.default_backend() != "cpu":
        raise ValueError("Use JAX_PLATFORMS=cpu for the CLASS control")
    with ClassEndpoint(
        args.reference_python, args.data, args.reference_workers, args.reference_level
    ) as reference:
        reference.setup["workers_s"] = time.perf_counter()-before
        return run(args, before, reference)


def run(args, before, reference=None):
    folder = args.out
    folder.mkdir(parents=True, exist_ok=args.resume)
    summary = folder/"summary.json"
    dev = jax.devices()[0]
    spec = json.loads((HERE.parent/"nuisance.json").read_text())
    names, center, scale, score, _ = build_target(args.data, spec)
    lowe = LowEForce.read(args.data, names)
    encode, decode = coordinates(names, center, scale, spec)
    cfg = dict(version=VERSION, seed=args.seed, order=args.order, radius=args.radius,
               chains=args.chains, steps=args.steps, dt=args.dt, ridge=args.ridge,
               rate=args.rate, names=names, center=center.tolist(), scale=scale.tolist(),
               jax=jax.__version__, blackjax=blackjax.__version__, device=dev.device_kind,
               solver="ABCMB Kvaerno5 warp FP64 moving radial", lens_reconstruction=False,
               target=["Plik_TTTEEE", "Commander_TT", "SimAll_EE", "prior"])
    if reference is not None:
        cfg.update(solver="CLASS 3.4.4.0 and Cobaya 3.6.2", reference_workers=args.reference_workers)
        cfg.update(reference.accuracy())
    if args.amplitude:
        cfg.update(amplitude=True)
    if args.foreground:
        cfg.update(foreground=args.foreground, layout="lower")
    if args.evolution != Evolution():
        cfg.update(solver=f"ABCMB {args.evolution.method} warp FP64 moving radial",
                   evolution=args.evolution.options())
    if args.projection != Projection():
        cfg.update(solver=f"ABCMB {args.evolution.method} warp FP64 evolution, moving radial",
                   projection=args.projection.options())
    if args.atomic_rates:
        cfg.update(atomic_rates=True)
    if args.evolution.pcr_precision != "fp64":
        cfg["solver"] += f", {args.evolution.pcr_precision} PCR"
    if args.modax:
        from modax_pe.live import configuration
        cfg.update(solver="ABCMB modax Rodas5P FP64 evolution, moving radial",
                   evolution=configuration(args.modax, args.rate))
    anchor_path = folder/"anchor.npz"
    checkpoint = folder/"checkpoint.npz"
    if args.resume:
        report = json.loads(summary.read_text())
        if report["config"] != cfg or not checkpoint.exists():
            raise ValueError("The run configuration must match the checkpoint")
        if hashlib.sha256(anchor_path.read_bytes()).hexdigest() != report["anchor_sha256"]:
            raise ValueError("The fixed coefficients have changed")
    else:
        report = dict(config=cfg, sessions=[], completed=0)
    session = dict(unix_start=time.time() - (time.perf_counter() - before))
    report["sessions"].append(session)

    def write():
        session.update(wall_s=time.perf_counter()-before,
                       peak_MiB=None if reference is not None else dev.memory_stats()["peak_bytes_in_use"]/2**20)
        tmp = summary.with_suffix(".part")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        tmp.replace(summary)

    write()
    batch = args.chains
    rows = jnp.asarray(center[:6]+np.array([[-.5], [.5]])*scale[:6])
    if reference is None:
        backend, options = Endpoint, args.evolution
        if args.modax:
            from modax_pe.live import ModaxEndpoint
            backend, options = ModaxEndpoint, args.modax
        solver, session["setup_s"] = timed(backend, rows, args.rate, options,
                                           args.projection, atomic_rates=args.atomic_rates)
    else:
        solver, session["setup_s"] = reference, reference.setup["workers_s"]
    session["binding_s"] = solver.setup
    print("Model setup", session["setup_s"], flush=True)
    if args.resume:
        local, root = recover(anchor_path)
    elif args.anchor_from:
        previous = read_anchor(args.anchor_from, cfg)
        anchor_path.write_bytes(previous)
        local, root = recover(anchor_path)
        report["anchor_sha256"] = hashlib.sha256(previous).hexdigest()
        session["reused_anchor"] = True
        write()
    else:
        (local, root), session["anchor_s"] = timed(
            coefficients, solver, center, scale, encode, decode, lowe, score, cfg, anchor_path)
        report["anchor_sha256"] = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
        write()
    if args.amplitude:
        encode, decode = amplitude_coordinates(encode, decode, center, scale)
    gradient, propose = dynamics(decode, score, lowe, args.steps, coupled=args.amplitude)
    refresh_foreground = None
    if args.foreground:
        from foreground import bind_refresh, triangular_root
        root = triangular_root(root)
        refresh_foreground = bind_refresh(
            args.data, names, center, spec, score, args.foreground, encode, decode, gradient, args.seed)

    @jax.jit
    def positions(z):
        x, ld, _, _ = decode(z@root.T)
        return x, ld

    def evaluate(x):
        if reference is None:
            c, _, trials, times = solver.compute(x[:, :6], False)
            expected = None
        else:
            c, expected, trials, times = solver.evaluate(x)
        parts, elapsed = timed(score, x, c)
        if expected is not None:
            np.testing.assert_allclose(parts, expected, atol=1.e-8, rtol=0.)
            parts = expected
        return c, trials, times, parts, elapsed

    if args.resume:
        with np.load(checkpoint) as f:
            start = int(f["completed"])
            key, z, lp, grad, parts = [jnp.asarray(f[k]) for k in ("key", "z", "logp", "grad", "parts")]
            x, ld = positions(z)
            np.testing.assert_allclose(f["x"], x, atol=1.e-12, rtol=1.e-13)
            np.testing.assert_allclose(lp, parts.sum(axis=1)+ld, atol=1.e-10, rtol=0.)
            np.testing.assert_allclose(grad, gradient(z, root, local)[0], rtol=1.e-9, atol=1.e-9)
            if refresh_foreground:
                retained = jnp.asarray(f["retained"])
                np.testing.assert_allclose(parts, score(x, retained), atol=1.e-8, rtol=0.)
        if start > args.rounds:
            raise ValueError("The checkpoint is already past the requested final round")
    else:
        start = 0
        key = jax.random.PRNGKey(args.seed)
        z = jnp.asarray(.55*np.random.default_rng(args.seed+1).normal(size=(batch, len(names))))
        x, ld = positions(z)
        c, trials, times, parts, session["score_s"] = evaluate(x)
        if refresh_foreground:
            retained = c
        (grad, good), session["kick_s"] = timed(gradient, z, root, local)
        if not np.all(good):
            raise ArithmeticError("Invalid reference force at the initial position")
        lp = parts.sum(axis=1)+ld
        save(folder/"seed.npz", x=x, c=c, parts=parts, ld=ld, z=z, logp=lp,
             grad=grad, key=key, trials=trials, timings=times)
        session["forward_first_s"] = times.tolist()
    state = z, lp, grad
    session["starting_round"] = start
    session["initialization_s"] = time.perf_counter()-before
    print("Ready", start, session, flush=True)
    write()
    block = []
    for i in range(start, args.rounds):
        t = time.perf_counter()
        proposal, path_s = timed(propose, key, *state, root, local, args.dt)
        key, keys, initial, trial, y, ld, fallbacks = proposal
        try:
            c, trials, times, exact, score_s = evaluate(y)
        except ArithmeticError:
            save(folder/"failed_proposal.npz", round=i, y=y, z=trial.position, keys=keys)
            raise
        (state, accept, prob, delta), test_s = timed(correct, keys, initial, trial, exact, ld)
        parts = jnp.where(accept[:, None], exact, parts)
        extra, cache = {}, {}
        costs = np.r_[path_s, times, score_s, test_s]
        if refresh_foreground:
            (state, parts, retained, extra), seconds = timed(
                refresh_foreground, i, state, parts, retained, c, accept, root, local)
            if not bool(np.all(extra["fg_valid"])):
                raise ArithmeticError(f"Invalid foreground update in round {i}")
            costs = np.r_[costs, seconds]
            cache["retained"] = retained
        x, _ = positions(state[0])
        row = jax.device_get(dict(x=x, parts=parts, z=state[0], logp=state[1],
                                 y=y, proposal=trial.position, raw=exact, ld=ld,
                                 key=key, keys=keys, p0=initial.momentum, p1=trial.momentum,
                                 accept=accept, prob=prob, delta=delta, fallback=fallbacks,
                                 trials=trials, stage_s=costs, **extra))
        if not all(np.isfinite(v).all() for v in row.values()):
            raise ArithmeticError(f"Nonfinite result in round {i}")
        row["seconds"] = time.perf_counter()-t
        block.append(row)
        if i < args.audit or (args.audit_every and (i+1)%args.audit_every == 0):
            save(folder/f"spectra_{i:06}.npz", c=c, x=y, raw=exact, **cache)
        if len(block) == args.block or i+1 in (1, 2, 4, 8, 16, args.rounds):
            data = {k: np.stack([m[k] for m in block]) for k in row}
            save(folder/f"block_{i+1-len(block):06}_{i+1:06}.npz", **data)
            save(checkpoint, completed=i+1, key=key, z=state[0], logp=state[1],
                 grad=state[2], parts=parts, x=x, **cache)
            report["completed"] = i+1
            print("Block", i+1, "accepted", data["accept"].mean(axis=0),
                  "seconds", round(float(data["seconds"].mean()), 4),
                  "fallbacks", int(data["fallback"].sum()), flush=True)
            block.clear()
            write()
        elif i < start+3:
            print("Round", i+1, row["accept"], row["delta"], row["seconds"], flush=True)
    session["unix_end"] = time.time()
    write()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference-python", type=Path,
                   help="Use the separate CLASS and Cobaya CPU interpreter for a control run")
    p.add_argument("--reference-workers", type=int, default=1)
    p.add_argument("--reference-level", choices=("base", "refined", "tight"), default="base",
                   help="Use the same CLASS numerical settings as replay_resolution")
    p.add_argument("--seed", type=int, default=218457)
    p.add_argument("--order", type=int, choices=(1, 2), default=2)
    p.add_argument("--radius", type=float, default=1.)
    p.add_argument("--ridge", type=float, default=.005)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--dt", type=float, default=.285)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--rate", type=int, default=512)
    p.add_argument("--modax", choices=("compact", "full", "loop", "reduced"),
                   help="Experimental double-precision modax RHS and Enzyme solver")
    p.add_argument("--atomic-rates", action="store_true",
                   help="Use the specialized CPU hydrogen solve on the pinned HyRex tables")
    p.add_argument("--amplitude", action="store_true",
                   help="Follow the high-ell amplitude degeneracy in the tau and ln(As) logits")
    p.add_argument("--foreground", type=int, default=0, metavar="CANDIDATES",
                   help="Draw a conditional Plik foreground proposal after HMC, e.g. 512 candidates")
    p.add_argument("--audit", type=int, default=5)
    p.add_argument("--audit-every", type=int, default=100)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--anchor-from", type=Path, help="Use a verified fixed pilot expansion")
    Evolution.arguments(p)
    Projection.arguments(p)
    a = p.parse_args()
    a.evolution = Evolution.parse(a, p)
    a.projection = Projection.parse(a, p)
    if min(a.steps, a.chains, a.rounds, a.block, a.rate) < 1 or min(a.audit, a.audit_every, a.foreground) < 0:
        p.error("Invalid counts")
    if any(not np.isfinite(v) or v <= 0. for v in (a.dt, a.radius, a.ridge)):
        p.error("Step size, radius and ridge must be positive")
    if a.modax and (a.reference_python is not None or a.evolution != Evolution()):
        p.error("Select one perturbation solver per process")
    if a.reference_level != "base" and a.reference_python is None:
        p.error("A CLASS accuracy choice requires --reference-python")
    if a.reference_python is not None:
        if not (a.anchor_from or a.resume) or not 1 <= a.reference_workers <= a.chains:
            p.error("The CPU control needs a fixed pilot or resume and 1 to chains workers")
        if a.evolution != Evolution() or a.projection != Projection() or a.atomic_rates:
            p.error("ABCMB solver options are unavailable in the CLASS control")
    main(a)
