"""Evaluate the original, zero-column and shared-step responses on identical inputs."""

from dataclasses import replace
from itertools import permutations
import time

import jax
import numpy as np

from .measure import measured, save
from .save_cost import differences, differing_bits, passive_work

ORDERS = tuple(permutations(("all", "passive", "shared")))


def controls(solver, opts, shared, *, lanes=False):
    from .evolution import solve
    from .band_force import N

    if not opts.passive_tau:
        raise ValueError("The shared-step arm requires the homogeneous tau shortcut")
    k = np.asarray(solver.model.PE.k_axis_perturbations)

    def build(skip):
        config = replace(opts, passive_tau=skip)
        return jax.jit(solve(k, N, config, controller="weighted_response"))

    methods = {"all": build(False), "passive": build(True), "shared": shared}
    if lanes:
        methods["lanes"] = jax.jit(
            solve(k, N, opts, controller="shared_response", lane_output=True)
        )
    return methods


def schedule(index, lanes):
    """Preserve every original order and alternate the adjacent layout comparison."""
    base = ORDERS[index % len(ORDERS)]
    if not lanes:
        return base
    i = base.index("shared") + (index % 2 == 0)
    return (*base[:i], "lanes", *base[i:])


def lane_comparison(shared, packed):
    ok, absolute, relative = jax.device_get(differences(shared, packed))
    changed = np.asarray(differing_bits(shared[0], packed[0]))
    if not np.isfinite([absolute, relative]).all():
        raise ArithmeticError("Nonfinite lane-save result")
    return dict(
        same_status_and_work=bool(ok),
        bitwise_changes=changed.tolist(),
        max_abs=absolute.tolist(),
        l2=relative.tolist(),
        exact=bool(ok and not np.any(changed)),
    )


def work_sums(work):
    if work.ndim != 4 or work.shape[-2] != 4 or work.shape[-1] not in (6, 7):
        raise ValueError("Expected four phases with two sets of counters")
    if np.any(work < 0):
        raise ArithmeticError("Negative adaptive count")
    lead, side = work[..., 2], work[..., 5]
    saved = work[..., 6] if work.shape[-1] == 7 else np.zeros_like(lead)
    if not np.all((saved == 0) | (saved == side)):
        raise ArithmeticError("A shortened direction must save a whole interval")

    def total(x):
        return x.sum(axis=(0, 1), dtype=np.int64).tolist()

    return dict(
        leader=total(lead),
        follower=total(side),
        omitted=total(saved),
        total=total(lead + 3 * side - saved),
    )


def evaluate(methods, physical, index):
    """Measure only synchronized device evolution and keep both numerical targets."""
    order = schedule(index, "lanes" in methods)
    result, elapsed, windows = {}, {}, {}
    for name in order:
        start = time.time()
        result[name], elapsed[name] = measured(methods[name], *physical)
        windows[name] = (start, time.time())
    original, reduced, shared = (result[k] for k in ("all", "passive", "shared"))
    work = {k: np.asarray(v[2]) for k, v in result.items()}
    counts = passive_work(work["all"], work["passive"])
    np.testing.assert_array_equal(work["shared"][..., :3], work["shared"][..., 3:6])
    ok, absdiff, _ = jax.device_get(differences(original, (*reduced[:2], reduced[2][..., :6])))
    if not ok or np.any(absdiff != 0):
        raise ArithmeticError("The passive shortcut changed the original physical response")
    bits = np.asarray(differing_bits(original[0], reduced[0]))
    report = dict(
        order=order,
        seconds=elapsed,
        windows=windows,
        bitwise_changes_by_column=bits.tolist(),
        counters={k: work_sums(w) for k, w in work.items()},
        **counts,
    )
    if "lanes" in methods:
        report["layout"] = lane_comparison(shared, result["lanes"])
    return shared, original, report


def write_control(root, index, columns, rows, state, clock, bg, geometry, recorded):
    from .band_force import validate

    history, status, work = state
    start = time.time()
    (c, parts, grad, jac), dt = measured(columns, rows, history, clock, bg, geometry)
    end = time.time()
    validate(*jax.device_get((c, parts, grad, status)))
    save(
        root,
        f"original_{index:03d}",
        rows=rows,
        c=c,
        parts=parts,
        grad=grad,
        stats=status,
        work=work,
        recorded=recorded,
    )
    if not index:
        save(root, "original_columns", jac=jac)
    return dt, (start, end)
