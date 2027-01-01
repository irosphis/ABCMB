"""Optional reuse of the selected Rodas interpolant at repeated clipped output times."""

import argparse
from pathlib import Path

MARKER = "\nABCMB_REUSE_PADDING = True\n"
FLAG = '    SELECTED = "abcmb_saves" in fn\n'
COMPUTE = "                            picked_value(theta, y, u, k, work, dT, h3, y_save)\n"
CHANGES = (
    (
        FLAG,
        FLAG + "    REUSE_PADDING = SELECTED and bool(getattr(plan.system.hook, "
        '"_abcmb_reuse_padding", False))\n',
    ),
    (
        COMPUTE,
        """                            # Slot zero is initial data, not a dense evaluation.
                            if not REUSE_PADDING or save_idx == 1 or times[save_idx] != times[save_idx-1]:
    """
        + COMPUTE,
    ),
)


def transform(source, *, undo=False):
    """Only the ordinal selector can reuse y_save. Every output write still executes."""
    if undo:
        if not source.endswith(MARKER):
            raise ValueError("Missing repeated-output marker")
        source = source[: -len(MARKER)]
    for before, after in CHANGES:
        a, b = (after, before) if undo else (before, after)
        if source.count(a) != 1:
            raise ValueError("Unexpected modax dense output implementation")
        source = source.replace(a, b)
    return source if undo else source + MARKER


def overlay(dest):
    from . import step_limit

    step_limit.build(
        dest,
        0.03,
        selected_saves=True,
        probe_window=True,
        probe_directed=True,
        stage_storage=True,
    )
    path = dest / "modax" / "_generated.py"
    original = path.read_text()
    patched = transform(original)
    if transform(patched, undo=True) != original:
        raise ValueError("Failed dense-output source round trip")
    compile(patched, str(path), "exec")
    path.write_text(patched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    overlay(parser.parse_args().dest)
