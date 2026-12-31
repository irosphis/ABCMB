"""Emit physical CMB sources inside the modax save. Only used in an isolated overlay."""

import argparse
from pathlib import Path

from .hierarchy import KEEP, compile_callback


def frozen_inputs(active, frozen):
    """Preserve the parameter slots used by the RHS and append any observer-only fields."""
    return (*frozen, *(j for j in KEEP if j not in active and j not in frozen))


def slots(active, frozen):
    indices = tuple(i for i in KEEP if i in active)
    extra = frozen_inputs(active, frozen)
    return tuple(
        f"x[{indices.index(j)}]" if j in active else f"p[{9 + extra.index(j)}]" for j in KEEP
    )


def build(layout):
    """Specialize the dense-output slots at code generation. No global moment history."""
    from modax._target import cuda
    from .source_moments import scalar

    fields = cuda.jit(device=True)(scalar)
    state = ", ".join(layout)
    weights = ", ".join(f"table[row, base + {i // 17}, {i % 17}]" for i in range(34))
    code = f"""
def observe(index, n, x, t, p, out, table, row):
    start = index * 5
    base = table.shape[1] - 2*(n-2) + 2*(index-1)
    # Endpoints belong to the integrator. Clipped samples outside
    # this phase have a different physical time in the output table.
    if index == 0 or index == n-1 or t != table[row,base,0]:
        for i in range(5):
            out[start+i] = 0.0
        return
    y = ({state},)
    b = ({weights},)
    a,v,d,pol,m = fields(p[0], t > p[2], y, b)
    # At the observer only the final matter density enters lensing.
    out[start] = a if index < n-2 else 0.0
    out[start+1] = v if index < n-2 else 0.0
    out[start+2] = d if index < n-2 else 0.0
    out[start+3] = pol if index < n-2 else 0.0
    out[start+4] = m
"""
    return cuda.jit(device=True)(compile_callback("observe", code, fields=fields))


def branch(old, index, time):
    indent = old[: len(old) - len(old.lstrip(" "))]
    fallback = "\n".join("    " + line for line in old.splitlines())
    return f"""{indent}if EMIT_SOURCES:
{indent}    observe({index}, n_save, y_save, {time}, p_local, hook_out[i], table, rows[i,0])
{indent}else:
{fallback}
"""


def transform(code, *, undo=False):
    """Add three writes for the start, an interior save, and the trailing endpoint."""
    ordinary = '    save_hook = fn.get("save_hook", absent)\n'
    register = '        fn["save_hook"] = fn["abcmb_saves"][3]\n'
    patch = [
        (
            register,
            register
            + """        channels = getattr(plan.system.hook, "_abcmb_sources", None)
        if channels is not None:
            from modax_pe.source_store import build as source_store
            fn["abcmb_channels"] = source_store(channels)
""",
        ),
        (
            ordinary,
            ordinary
            + """    EMIT_SOURCES = "abcmb_channels" in fn
    observe = fn.get("abcmb_channels", absent)
""",
        ),
    ]
    for old, index, t in (
        (
            "            save_hook(0, y_save, times[0], p_local, hook_out[i], pbuf, hseed)\n",
            "0",
            "times[0]",
        ),
        (
            """                        save_hook(
                            save_idx,
                            y_save,
                            times[save_idx],
                            p_local,
                            hook_out[i],
                            pbuf,
                            hseed,
                        )
""",
            "save_idx",
            "times[save_idx]",
        ),
        (
            """                save_hook(
                    save_idx, y_save, times[save_idx], p_local, hook_out[i], pbuf, hseed
                )
""",
            "save_idx",
            "times[save_idx]",
        ),
    ):
        patch.append((old, branch(old, index, t)))
    tag = "\nABCMB_PHYSICAL_SOURCES = True\n"
    if undo:
        if not code.endswith(tag):
            raise ValueError("Missing source-save marker")
        code = code[: -len(tag)]
    for a, b in patch:
        old, new = (b, a) if undo else (a, b)
        if code.count(old) != 1:
            raise ValueError("Unexpected modax save layout")
        code = code.replace(old, new)
    return code if undo else code + tag


def overlay(destination):
    from .step_limit import build as copy_solver

    copy_solver(destination, 0.03, selected_saves=True)
    path = destination / "modax" / "_generated.py"
    original = path.read_text()
    code = transform(original)
    if transform(code, undo=True) != original:
        raise ValueError("Source-store transform must be reversible")
    compile(code, str(path), "exec")
    path.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    overlay(p.parse_args().destination)
