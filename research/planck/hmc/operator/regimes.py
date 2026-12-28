"""Count active perturbation equations at accepted steps and at implicit stages."""

import argparse
from pathlib import Path
import json
from unittest.mock import patch

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import prepare, stages

HMC = Path(__file__).resolve().parents[1]


def switches(pe, k, bg, params):
    """Monotone k*tau crossings, retaining ABCMB's separate RSA grid lookup."""
    cuts = jnp.array([pe.specs["ufa_ktau_trigger"], pe.specs["3efa_ktau_trigger"]])

    def bisect(_, pair):
        left, right = pair
        mid = (left + right) / 2
        early = k * jax.vmap(bg.tau)(mid) <= cuts
        return jnp.where(early, mid, left), jnp.where(early, right, mid)

    low = -17 * jnp.ones_like(cuts, dtype=float)
    left, _ = jax.lax.fori_loop(0, 55, bisect, (low, jnp.zeros_like(low)))
    times = jnp.where(k * bg.tau(0.) > cuts, left, 1.)
    return jnp.append(times, pe.get_rsa_switch(k, (bg, params)))


def widths(pe):
    """Rows with active slopes. Frozen state entries can still affect active rows."""
    active = {}
    for code in range(8):
        n = 1
        for s in pe.species_list:
            if code & 4 and s.use_rsa:
                continue
            if hasattr(s, "ufa_ktau_trigger") and code & 1:
                n += 3
            elif hasattr(s, "three_efa_ktau_trigger"):
                n += 3 if code & 2 else s.num_equations - 3
            else:
                n += s.num_equations
        active[code] = n
    return active


def observe(pe, args):
    # Instrument the isolated forward diagnostic only. Retain the exact
    # integrator, tolerances and controller. Save accepted times in place
    # of the much larger space of interpolated perturbation histories.
    original = diffrax.diffeqsolve

    def instrument(*a, **kw):
        kw["saveat"] = diffrax.SaveAt(t0=True, steps=True, solver_state=True,
                                      fn=lambda t, y, args: t)
        return original(*a, **kw)

    def one(k, bg, params):
        cuts = switches(pe, k, bg, params)
        times, stats = pe.evolution_one_k(k, jnp.zeros(1), (bg, params), return_stats=True)
        return times, cuts, stats["num_steps"], stats["num_rejected_steps"]

    pair = jax.vmap(one, in_axes=(None, 0, 0))
    slab = jax.jit(jax.vmap(pair, in_axes=(0, None, None)))
    out = []
    with patch.object(diffrax, "diffeqsolve", instrument):
        for k in pe.k_axis_perturbations.reshape(2, 100):
            out.append(jax.device_get(slab(k, *args)))
    return tuple(np.concatenate(v) for v in zip(*out, strict=True))


def summarize(rows, shape):
    t, cuts, attempts, rejects = rows
    valid = np.arange(t.shape[-1] - 1) < (attempts - rejects)[..., None]
    assert (np.isfinite(t).sum(-1) == attempts - rejects + 1).all()
    assert np.all(np.diff(np.where(np.isfinite(t), t, 1.), axis=-1)[valid] > 0.)
    left, right = t[..., :-1][valid], t[..., 1:][valid]
    bounds = np.broadcast_to(cuts[:, :, None, :], (*valid.shape, 3))[valid]
    tab = np.asarray(diffrax.Kvaerno5.tableau.c)
    # Reconstruct accepted stage times. The controller can move the
    # start by one ULP at a jump. Classify this diagnostic as an estimate.
    times = left[:, None] + (right - left)[:, None] * tab
    flags = ((times[..., None] > bounds[:, None, :]) * np.array([1, 2, 4])).sum(-1)
    active = np.array([shape[i] for i in range(8)])[flags]
    rows_per_code = {str(i): dict(rows=shape[i], stages=int((flags == i).sum()))
                     for i in range(8) if (flags == i).any()}
    return dict(attempts=int(attempts.sum()), rejected=int(rejects.sum()), accepted=int(valid.sum()),
                stage_times=tab.tolist(), implicit_stages=int(active.size), regimes=rows_per_code,
                changed_within_step=int(np.sum(np.ptp(flags, axis=-1) != 0)),
                mean_active=float(np.mean(active)), mean_inactive=float(103 - np.mean(active)),
                row_fraction=float(np.mean(active) / 103))


def run(path):
    points = json.loads((HMC / "stage/points.json").read_text())
    x = jnp.asarray(points["seed_x"])[:, :6]
    model = prepare(x, grid="sparse", implicit_jvp="shared", indexed_saves=True,
                    compact_history=True, row_major=True)
    pe = model.PE
    shape = widths(pe)
    print("Widths", shape, flush=True)
    _, (background, _, _) = stages(model)
    args, _, _ = jax.block_until_ready(background(x, False))
    print("Background ready", flush=True)
    rows = observe(pe, args)
    out = summarize(rows, shape)
    control = json.loads((HMC / "shared/steps.json").read_text())
    out["step_count_changes"] = int(np.count_nonzero(rows[2] != control["steps"]))
    out["rejection_count_changes"] = int(np.count_nonzero(rows[3] != control["rejected_by_mode"]))
    out["device"] = jax.devices()[0].device_kind
    out["jax"] = jax.__version__
    path.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
