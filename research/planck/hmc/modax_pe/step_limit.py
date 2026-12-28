"""Build an isolated control for the missing modax 0.9.0 maximum step option.

This copies one installed distribution into a new scratch directory. Only
its trial step is capped. Place the directory first on PYTHONPATH in a
*separate* process. Never modify the installed library or use this copy for
the stock benchmark.
"""

import argparse
import shutil
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

ORIGINAL = "61ff5c7b2de24a6b2463ebad4312b3f0b91e9c36fe92858725e02243a812cb09"
LINE = "            dt_use = dt\n"


def source():
    return Path(find_spec("modax").origin).parent / "_generated.py"


def describe():
    code = source().read_bytes()
    digest = sha256(code).hexdigest()
    for step in (0.03, 0.015, 0.0075):
        replacement = f"            dt_use = min(dt, {step})\n".encode()
        if replacement in code:
            check = code.replace(replacement, LINE.encode())
            if sha256(check).hexdigest() == ORIGINAL:
                return {"source_sha256": digest, "max_step": step}
    if digest != ORIGINAL:
        raise ValueError("Unrecognized modax 0.9.0 generated kernel")
    return {"source_sha256": digest, "max_step": None}


def build(destination, step):
    current = source()
    body = current.read_text()
    if describe()["max_step"] is not None or body.count(LINE) != 1:
        raise ValueError("Build from an original modax 0.9.0 installation")
    if step not in (0.03, 0.015, 0.0075):
        raise ValueError("Use an ABCMB step ceiling")
    target = destination / "modax"
    shutil.copytree(current.parent, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    changed = body.replace(LINE, f"            dt_use = min(dt, {step})\n")
    file = target / current.name
    file.write_text(changed)
    print(file, sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--step", type=float, default=0.03)
    args = p.parse_args()
    build(args.destination, args.step)
