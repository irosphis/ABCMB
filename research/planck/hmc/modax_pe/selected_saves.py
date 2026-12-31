"""Dense output for a static state selector, including first-order directions.

A save copies a fixed subset of the state. Consequently it copies the
same subset in each sensitivity column. Neither the upstream background
nor an Enzyme call is needed to reconstruct this particular observation.
"""

from operator import index as integer

import numpy as np


def selector(name, columns):
    from .hierarchy import compile_callback

    ids = tuple(map(integer, columns))
    if not ids or tuple(sorted(set(ids))) != ids or ids[0] < 0:
        raise ValueError("Expected a nonempty ordered set of state indices")
    body = ", ".join(f"y[{i}]" for i in ids)
    pick = compile_callback(name, f"def {name}(y,t,p,u):\n    return ({body},)\n")
    pick._abcmb_selection = ids
    return pick


def layout(plan, meth, options):
    """Return the physical ABI order only for selectors generated above."""
    system = plan.system
    ids = getattr(system.hook, "_abcmb_selection", None)
    if (
        ids is None
        or options.save_history
        or system.outputs is not None
        or not meth.implicit
        or meth.explicit
        or plan.n2
    ):
        return None
    channels = getattr(system.hook, "_abcmb_sources", None)
    if (
        ids != tuple(system.save_states)
        or (5 if channels is not None else len(ids)) != system.n_hook
        or (channels is not None and (plan.ns or len(channels) != 25))
        or ids[-1] >= plan.n
        or plan.size != (1 + plan.ns) * plan.n
    ):
        raise ValueError("Inconsistent ABCMB dense-output layout")
    return tuple(j + col * plan.n for col in range(1 + plan.ns) for j in ids)


def build(indices, terms):
    """Use compact ordinal scratch while stage and boundary arrays stay full width."""
    from modax._target import cuda

    index = np.asarray(indices, dtype=np.int32)
    width = len(indices)

    @cuda.jit(device=True)
    def prepare(k, work, dt, h3):
        ids = cuda.const.array_like(index)
        for i in range(width):
            w, d, h = terms(k, ids[i])
            work[i] = w
            dt[i] = d
            h3[i] = h

    @cuda.jit(device=True)
    def inside(theta, y, u, k, work, dt, h3, out):
        ids = cuda.const.array_like(index)
        a = 1.0 - theta
        for i in range(width):
            j = ids[i]
            end = u[j] + k[7, j]
            out[i] = a * y[j] + theta * (end + a * (work[i] + theta * (dt[i] + theta * h3[i])))

    @cuda.jit(device=True)
    def copy(out, state):
        ids = cuda.const.array_like(index)
        for i in range(width):
            out[i] = state[ids[i]]

    @cuda.jit(device=True)
    def store(slot, x, t, p_local, acc, pbuf, hseed):
        base = width * slot
        for i in range(width):
            acc[base + i] = x[i]

    return prepare, inside, copy, store


# Each substitution refers to one exact line of the pinned modax build.
# The pre-existing dense path is available for all other hooks.
PATCH = (
    (
        '    fn["save_hook"] = _make_hook(plan, fn["seed"])\n',
        """    from modax_pe.selected_saves import build as select_build, layout as select_layout
    selected = select_layout(plan, meth, options)
    if selected is None:
        fn["save_hook"] = _make_hook(plan, fn["seed"])
    else:
        fn["abcmb_saves"] = select_build(selected, R.dense_terms())
        fn["abcmb_count"] = len(selected)
        fn["save_hook"] = fn["abcmb_saves"][3]
""",
    ),
    (
        "    HOOK_READS = HAS_HOOK and READS\n",
        """    SELECTED = "abcmb_saves" in fn
    HOOK_READS = HAS_HOOK and READS and not SELECTED
""",
    ),
    (
        "    ZERO, Y_SAVE = max(P, size), size if HAS_HOOK else 1\n",
        """    ZERO, Y_SAVE = max(P, size), size if HAS_HOOK else 1
    Y_SAVE = fn.get("abcmb_count", Y_SAVE)
    H3_SIZE = fn.get("abcmb_count", size)
""",
    ),
    (
        "            h3 = cuda.local.array(size, real)\n",
        "            h3 = cuda.local.array(H3_SIZE, real)\n",
    ),
    ("    PICKED = (\n", "    PICKED = SELECTED or (\n"),
    (
        "        R.picked_dense(plan.system.save_states, size)\n",
        """        fn["abcmb_saves"][:3] if SELECTED else
        R.picked_dense(plan.system.save_states, size)
""",
    ),
)


def transform(code, *, undo=False):
    """Apply or remove every substitution, failing on a modified kernel."""
    for original, replacement in PATCH:
        old, new = (replacement, original) if undo else (original, replacement)
        if code.count(old) != 1:
            raise ValueError("Unexpected modax output implementation")
        code = code.replace(old, new)
    return code
