"""Build an isolated control for the missing modax 0.9.0 maximum step option.

This copies one installed distribution into a new scratch directory. The
default caps the trial step. An optional experiment supplies ABCMB's affine
Jacobian on tagged interval callbacks. Use the directory first on PYTHONPATH
in a separate process. Never modify the installation or use this copy for
the stock benchmark.
"""

import argparse
import shutil
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

ORIGINAL = "61ff5c7b2de24a6b2463ebad4312b3f0b91e9c36fe92858725e02243a812cb09"
LINE = "            dt_use = dt\n"
SPARSE = '        solver = sparse_direct_solver_for(plan.pattern, meth.ordering, "never")\n'
DIRECTED = """        if hasattr(plan.system.rhs, "_abcmb_interval") and meth.ordering == "amd":
            from modax_pe.directed import solver as ordered_solver
            solver = ordered_solver(plan.pattern)
        else:
            solver = sparse_direct_solver_for(plan.pattern, meth.ordering, "never")
"""
PROBE_DIRECTED = DIRECTED.replace(
    'meth.ordering == "amd":',
    'meth.ordering == "amd" and getattr(plan.system.hook, "_abcmb_directed", False):',
)
JAC = "    jac = R._make_literal_seed_jacobian(\n"
DIRECT = """    if hasattr(plan.system.rhs, "_abcmb_interval"):
        from modax_pe.affine import writer

        jac = writer(plan, structure, tangent, clear, lu_dtype)
    else:
        jac = R._make_literal_seed_jacobian(
"""
STEP = "    @cuda.jit(device=True)\n    def step(\n"
ROLLED = """    if LOOP and ns > 0 and not plan.n2 and hasattr(plan.system.rhs, "_abcmb_interval"):
        from modax_pe.rolled import build as build_rolled
        loop_stages = build_rolled(
            n, size, lu_dtype, write, stage_solve, stage_time, a_rows, c_rows, d_row
        )

"""
COUPLED = ROLLED.replace(
    "        loop_stages = build_rolled(",
    "        from modax_pe.coupling import eligible\n"
    "        shared = (plan, seed, solve_local) if eligible(plan) else None\n"
    "        loop_stages = build_rolled(",
).replace("a_rows, c_rows, d_row", "a_rows, c_rows, d_row, shared")


FIELDS = COUPLED.replace("d_row, shared", "d_row, shared, stage_fields=True")


def source():
    return Path(find_spec("modax").origin).parent / "_generated.py"


PROBE_AT = "    WRITES, WAITS = writes, waits\n"
PROBE = PROBE_AT + '    PREFIX = bool(getattr(plan.system.hook,"_abcmb_window",False))\n'


HIERARCHY = PROBE + '    EARLY = bool(getattr(plan.system.hook,"_abcmb_early",False))\n'


def ceiling(step, source_window=False):
    """Select a controller from the tagged reader and the immutable upstream id."""
    if source_window == "hierarchy":
        return (
            ceiling(step, "probe")
            + "            if PREFIX and EARLY and rows[i, 0] % 4 != 0:\n                dt_use = dt\n"
        )
    if source_window == "followers":
        # The upstream table retains the original (cosmology, copy)
        # order, even when trajectory rows are permuted for GPU warps.
        return (
            ceiling(step)
            + "            if PREFIX and rows[i, 0] % 4 != 0:\n                dt_use = dt\n"
        )
    if source_window == "probe":
        return ceiling(step) + "            if PREFIX:\n    " + ceiling(step, True)
    limit = f"max({step}, times[1] - t)" if source_window else str(step)
    return f"            dt_use = min(dt, {limit})\n"


def describe():
    code = source().read_bytes()
    digest = sha256(code).hexdigest()
    tag = {}
    if b"ABCMB_REUSE_PADDING = True" in code:
        from .reuse_padding import transform

        code = transform(code.decode(), undo=True).encode()
        tag["padded_outputs"] = "probe"
    if b"ABCMB_LANE_SAVES = 8" in code:
        from .lane_saves import LANES, transform

        code = transform(code.decode(), undo=True).encode()
        tag["lane_saves"] = LANES
    if b"ABCMB_SHARED_STEPS = True" in code:
        from .shared_steps import transform
        from .growth_guard import settings

        code = transform(code.decode(), undo=True).encode()
        tag["shared_steps"] = settings()
    if code.count(PROBE_DIRECTED.encode()) == 1:
        code = code.replace(PROBE_DIRECTED.encode(), SPARSE.encode())
        tag["ordering"] = "probe"
    elif code.count(DIRECTED.encode()) == 1:
        code = code.replace(DIRECTED.encode(), SPARSE.encode())
        tag["ordering"] = "directed"
    if b"from modax_pe.stage_storage import" in code:
        from .stage_storage import TAGGED, transform

        probe_slots = TAGGED.encode() in code
        code = transform(code.decode(), undo=True, probe=probe_slots).encode()
        tag["stage_storage"] = "probe" if probe_slots else "increments"
    if b"ABCMB_GROWTH_GUARD = True" in code:
        from .growth_guard import settings, transform

        code = transform(code.decode(), undo=True).encode()
        tag.update(ceiling_scope="growth", guard=settings())
    if b"ABCMB_PHYSICAL_SOURCES = True" in code:
        from .source_store import transform

        code = transform(code.decode(), undo=True).encode()
        tag["physical_sources"] = True
    if b"from modax_pe.selected_saves import" in code:
        from .selected_saves import transform

        code = transform(code.decode(), undo=True).encode()
        tag["saves"] = "selection"
    if code.count((FIELDS + STEP).encode()) == 1:
        code = code.replace((FIELDS + STEP).encode(), (COUPLED + STEP).encode())
        tag["stage_fields"] = "repeated_time"
    if code.count((COUPLED + STEP).encode()) == 1:
        code = code.replace((COUPLED + STEP).encode(), (ROLLED + STEP).encode())
        tag["coupling"] = "early_channels"
    if code.count((ROLLED + STEP).encode()) == 1:
        code = code.replace((ROLLED + STEP).encode(), STEP.encode())
        tag["stages"] = "rolled"
    if code.count(DIRECT.encode()) == 1:
        code = code.replace(DIRECT.encode(), JAC.encode())
        tag["jacobian"] = "abcmb_affine"
    hierarchy = code.count(HIERARCHY.encode()) == 1
    probe = code.count(PROBE.encode()) == 1
    if probe:
        code = code.replace((HIERARCHY if hierarchy else PROBE).encode(), PROBE_AT.encode())
    variants = ("hierarchy",) if hierarchy else ("probe", "followers") if probe else (False, True)
    for step in (0.03, 0.015, 0.0075):
        for window in variants:
            replacement = ceiling(step, window).encode()
            if replacement in code:
                check = code.replace(replacement, LINE.encode())
                if sha256(check).hexdigest() == ORIGINAL:
                    if window:
                        tag["ceiling_scope"] = window if probe else "source_window"
                    return {"source_sha256": digest, "max_step": step, **tag}
    if digest != ORIGINAL:
        raise ValueError("Unrecognized modax 0.9.0 generated kernel")
    return {"source_sha256": digest, "max_step": None}


def build(
    destination,
    step,
    *,
    affine=False,
    rolled=False,
    coupled=False,
    selected_saves=False,
    directed=False,
    probe_directed=False,
    stage_fields=False,
    stage_storage=False,
    source_window=False,
    probe_window=False,
    adaptive_followers=False,
):
    current = source()
    body = current.read_text()
    if describe()["max_step"] is not None or body.count(LINE) != 1:
        raise ValueError("Build from an original modax 0.9.0 installation")
    if step not in (0.03, 0.015, 0.0075):
        raise ValueError("Use an ABCMB step ceiling")
    if stage_storage and (rolled or coupled or stage_fields):
        raise ValueError("In-place increments require the unrolled solve")
    if probe_directed and (directed or affine or rolled or coupled or not selected_saves):
        raise ValueError("Probe ordering only on the native unrolled solver with selected saves")
    matrix = stage_fields and coupled and affine
    primal = not any((affine, rolled, coupled, stage_fields, stage_storage, directed))
    if probe_window and (
        source_window or not (selected_saves and (matrix or probe_directed or primal))
    ):
        raise ValueError("Use selected saves with a primal, complete matrix or ordering comparison")
    if adaptive_followers not in (False, True, "all", "hierarchy"):
        raise ValueError("Unknown adaptive follower schedule")
    if adaptive_followers and (probe_window or source_window or not selected_saves or step != 0.03):
        raise ValueError(
            "Use adaptive followers with selected saves and the ordinary anchor ceiling"
        )
    target = destination / "modax"
    shutil.copytree(current.parent, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    policy = "followers" if adaptive_followers else "probe" if probe_window else source_window
    if adaptive_followers == "hierarchy":
        policy = "hierarchy"
    changed = body.replace(LINE, ceiling(step, policy))
    if probe_window or adaptive_followers:
        if changed.count(PROBE_AT) != 1:
            raise ValueError("Missing the generated system flags")
        changed = changed.replace(PROBE_AT, HIERARCHY if policy == "hierarchy" else PROBE)
    if affine:
        if changed.count(JAC) != 1:
            raise ValueError("Missing modax sparse Jacobian builder")
        changed = changed.replace(JAC, DIRECT)
    if stage_fields and not coupled:
        raise ValueError("Stage fields require --coupled")
    if rolled or coupled:
        if changed.count(STEP) != 1:
            raise ValueError("Missing modax Rodas5P step")
        loop = COUPLED if coupled else ROLLED
        changed = changed.replace(STEP, (FIELDS if stage_fields else loop) + STEP)
    if stage_storage:
        from .stage_storage import transform

        changed = transform(changed, probe=probe_directed)
    if selected_saves:
        from .selected_saves import transform

        changed = transform(changed)
    if directed or probe_directed:
        if changed.count(SPARSE) != 1:
            raise ValueError("Missing modax sparse factorization selector")
        changed = changed.replace(SPARSE, PROBE_DIRECTED if probe_directed else DIRECTED)
    file = target / current.name
    file.write_text(changed)
    print(file, sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--step", type=float, default=0.03)
    p.add_argument(
        "--directed", action="store_true", help="Order the ABCMB sparse solve by directed fill"
    )
    p.add_argument("--affine", action="store_true", help="Generate the ABCMB sparse state matrix")
    p.add_argument("--rolled", action="store_true", help="Share the solve in buffered stage loops")
    p.add_argument(
        "--coupled",
        action="store_true",
        help="Reuse early matrix derivatives in the shared stage loop",
    )
    p.add_argument(
        "--stage-storage",
        action="store_true",
        help="Reuse the unrolled stage storage, only on tagged readers with --probe-directed",
    )
    p.add_argument(
        "--stage-fields",
        action="store_true",
        help="Reuse the background and its tangent for equal Rodas5P stage times with --coupled",
    )
    p.add_argument(
        "--probe-directed",
        action="store_true",
        help="Use directed elimination only on tagged unrolled readers",
    )
    p.add_argument(
        "--probe-window",
        action="store_true",
        help="Compare unrestricted prefixes only on the tagged experimental reader",
    )
    p.add_argument(
        "--adaptive-followers",
        choices=("all", "hierarchy"),
        default=False,
        help="Apply the ceiling to the primary only in tagged four-copy response problems",
    )
    p.add_argument(
        "--source-window",
        action="store_true",
        help="Apply the maximum step to dense output and let the embedded error control the prefix",
    )
    p.add_argument(
        "--selected-saves",
        action="store_true",
        help="Project the continuous extension onto literal state selectors and their tangent columns",
    )
    args = p.parse_args()
    build(
        args.destination,
        args.step,
        affine=args.affine,
        rolled=args.rolled,
        coupled=args.coupled,
        selected_saves=args.selected_saves,
        directed=args.directed,
        probe_directed=args.probe_directed,
        stage_fields=args.stage_fields,
        stage_storage=args.stage_storage,
        source_window=args.source_window,
        probe_window=args.probe_window,
        adaptive_followers=args.adaptive_followers,
    )
