"""One persistent single-threaded, non-JAX Cobaya worker. Binary stdin and stdout."""

import os
from pathlib import Path
import sys


def serve(data, level="base"):
    # Keep library diagnostics out of the fixed-size binary reply stream.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from control import check_model, get_model, LIMITS, NAMES, np, SPEC
    # The worker runs in the non-JAX environment with no inherited PYTHONPATH.
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from replay_resolution import configure

    normalization = -sum(np.log(r-l) for l, r in LIMITS)
    for option in SPEC.values():
        if "prior" in option:
            p = option["prior"]
            if p["dist"] == "norm":
                normalization -= np.log(p["scale"]*np.sqrt(2.*np.pi))
            else:
                normalization -= np.log(p["max"]-p["min"])
    normalization -= np.log(3.*np.sqrt(2.*np.pi))  # External SZ prior.
    model = get_model(configure(data, level))
    check_model(model)
    output.write(b"READY")
    output.flush()
    while raw := sys.stdin.buffer.read(8*len(NAMES)):
        x = np.frombuffer(raw, dtype="<f8")
        post = model.logposterior(dict(zip(NAMES, x, strict=True)))
        parts = np.array([*post.loglikes, sum(post.logpriors)-normalization])
        if not np.isfinite(parts).all():
            raise ArithmeticError("Invalid CLASS or Cobaya score")
        cl = model.provider.get_Cl(ell_factor=False, units="FIRASmuK2")
        cube = np.stack([cl[k][:2509] for k in ("tt", "ee", "bb", "te")])
        if cube.shape != (4, 2509) or not np.isfinite(cube).all():
            raise ArithmeticError("Unexpected CLASS spectra")
        output.write(np.asarray(parts, dtype="<f8").tobytes())
        output.write(np.asarray(cube, dtype="<f8").tobytes())
        output.flush()
    model.close()
    output.close()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "base")
