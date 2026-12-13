"""Component checks with exact foreground/calibration derivatives and discrete lowE."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from target import build_target


def run(data, source, output):
    spec = json.loads(Path(__file__).resolve().parents[1].joinpath("nuisance.json").read_text())
    names, center, scale, score, _ = build_target(data, spec)
    a = np.load(source)
    x, c = map(jnp.asarray, (a["x"], a["c"]))
    has_jac = "jac" in a.files

    @jax.jit
    def directional(y, s, dx, dc):
        return jax.jvp(score, (y, s), (dx, dc))[1]

    checks = {}
    for i in range(0 if has_jac else 6, len(names)):
        dx = jnp.zeros_like(x).at[:, i].set(scale[i])
        dc = jnp.zeros_like(c) if i >= 6 else jnp.asarray(a["jac"][i]) * scale[i]
        ad = np.asarray(directional(x, c, dx, dc))
        assert np.isfinite(ad).all()
        # The foreground derivatives and the score pullback use a fixed spectrum or a
        # supplied *tangent*. Only the separate fd runs redo the physical ODE.
        estimates = []
        for h in (0.04, 0.004, 0.0004):
            v = np.asarray(
                (score(x + h * dx, c + h * dc) - score(x - h * dx, c - h * dc)) / (2 * h)
            )
            estimates.append(
                dict(
                    step=h,
                    derivative=v.tolist(),
                    max_smooth_abs=float(abs((v - ad)[:, [0, 1, 3]]).max()),
                )
            )
        checks[names[i]] = dict(ad=ad.tolist(), estimates=estimates)
    test = score(x, c)
    scale_ee = jnp.zeros_like(c).at[:, 1, 2:30].set(c[:, 1, 2:30])
    ad = directional(x, c, jnp.zeros_like(x), scale_ee)
    low = {
        str(s): np.asarray(score(x, c + s * scale_ee)[:, 2] - test[:, 2]).tolist()
        for s in (1e-8, 1e-6, 1e-4, 0.001, 0.01, 0.03)
    }
    assert np.all(np.asarray(ad[:, 2]) == 0) and np.any(np.array(list(low.values())) != 0)
    print("lowE response", low)
    for n in range(3):
        vals = {k: v["estimates"][n]["max_smooth_abs"] for k, v in checks.items()}
        print("max error in proposal units", n, max(vals, key=vals.get), max(vals.values()))
    report = dict(checks=checks, lowE_direction=ad[:, 2].tolist(), lowE_response=low)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.data, a.source, a.output)
