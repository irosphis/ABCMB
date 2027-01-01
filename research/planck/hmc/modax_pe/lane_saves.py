"""Group eight trajectory writes per 32-byte device memory sector.

The ODE and the interpolant are unchanged. The hook still owns exactly
one element for each (trajectory, time, selected field). Only its address
changes. The tail of an incomplete tile uses the ordinary layout.
"""

import argparse
from pathlib import Path

LANES = 8
MARKER = "\nABCMB_LANE_SAVES = 8\n"


def build(width):
    from modax._target import cuda

    @cuda.jit(device=True)
    def store(row, slot, n, x, output):
        if slot < n - n % LANES and row < output.shape[0] - output.shape[0] % LANES:
            lane = row % LANES
            page = row - lane + slot % LANES
            base = (slot - slot % LANES) * width + lane
            for j in range(width):
                output[page, base + LANES * j] = x[j]
        else:
            for j in range(width):
                output[row, slot * width + j] = x[j]

    return store


def restore(q):
    """Return the ordinary (trajectory, time, column, field) array."""
    import jax.numpy as jnp

    if q.ndim != 4 or q.shape[2] != 2:
        raise ValueError("Require primal and one live tangent per trajectory")
    rows, times, cols, fields = q.shape
    full = rows - rows % LANES
    stop = times - times % LANES
    if full == 0 or stop == 0:
        return q
    x = q[:full, :stop].reshape(full // LANES, LANES, stop // LANES, cols, fields, LANES)
    x = x.transpose(0, 5, 2, 1, 3, 4).reshape(full, stop, cols, fields)
    if stop < times:
        x = jnp.concatenate((x, q[:full, stop:]), axis=1)
    return jnp.concatenate((x, q[full:])) if full != rows else x


def transform(code, *, undo=False):
    """Install a tagged device write at the three output sites in modax 0.9.0."""
    if undo:
        if not code.endswith(MARKER):
            raise ValueError("Missing lane save marker")
        code = code[: -len(MARKER)]
    register = '        fn["save_hook"] = fn["abcmb_saves"][3]\n'
    call = '    save_hook = fn.get("save_hook", absent)\n'
    changes = [
        (
            register,
            register
            + """        if getattr(plan.system.hook, "_abcmb_lanes", False):
            from modax_pe.lane_saves import build as lane_store
            fn["lane_write"] = lane_store(len(selected))
""",
        ),
        (
            call,
            call
            + """    LANE_OUTPUT = "lane_write" in fn
    lane_write = fn.get("lane_write", absent)
""",
        ),
    ]
    for site, slot in (
        ("            save_hook(0, y_save, times[0], p_local, hook_out[i], pbuf, hseed)\n", "0"),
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
        ),
        (
            """                save_hook(
                    save_idx, y_save, times[save_idx], p_local, hook_out[i], pbuf, hseed
                )
""",
            "save_idx",
        ),
    ):
        pad = site[: len(site) - len(site.lstrip(" "))]
        normal = "".join("    " + s for s in site.splitlines(keepends=True))
        tile = f"{pad}if LANE_OUTPUT:\n{pad}    lane_write(i, {slot}, n_save, y_save, hook_out)\n{pad}else:\n"
        changes.append((site, tile + normal))
    for a, b in changes:
        before, after = (b, a) if undo else (a, b)
        if code.count(before) != 1:
            raise ValueError("Unexpected modax write site")
        code = code.replace(before, after)
    return code if undo else code + MARKER


def overlay(dest):
    from . import shared_steps

    shared_steps.overlay(dest)
    path = dest / "modax" / "_generated.py"
    original = path.read_text()
    code = transform(original)
    if transform(code, undo=True) != original:
        raise ValueError("Failed source round trip")
    compile(code, str(path), "exec")
    path.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    overlay(p.parse_args().destination)
