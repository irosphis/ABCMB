"""Exercise accepted and rejected sky selection with real fixed Plik inputs."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from dynamics import amplitude_coordinates, coordinates
from foreground import FIXED, triangular_root
from target import build_target

from .conditional_step import build


def run(data, source, output, candidates=512, steps=64, seed=377819, multiple_try=False):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use a CPU process with double precision enabled")
    now = time.monotonic()
    with np.load(source / "initial.npz", allow_pickle=False) as f:
        x, c, z, parts, lp = [jnp.asarray(f[k]) for k in ("x", "c", "z", "parts", "value")]
    with np.load(source / "metric.npz", allow_pickle=False) as f:
        root = triangular_root(f["root"])
        shift = jnp.asarray(f["shift"])
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(data, spec)
    encode, decode = amplitude_coordinates(*coordinates(names, center, scale, spec), center, scale)
    np.testing.assert_allclose(x, decode(shift)[0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(parts, score(x, c), rtol=0, atol=1e-8)
    law, columns = build(
        data,
        names,
        center,
        spec,
        score,
        candidates,
        seed,
        shift,
        encode,
        decode,
        multiple_try=multiple_try,
    )

    def move(state, index):
        take = (index + jnp.arange(len(x))) % 3 != 0
        # Select the same true sky on both branches. A wrong choice of
        # retained state injects a NaN into the score or the checkpoint.
        cache = (jnp.where(take[:, None, None], jnp.nan, c), state[6])
        offer = jnp.where(take[:, None, None], c, jnp.nan)
        end, fg = law(state[:5], cache, offer, take, root, jnp.asarray(False))
        old = decode(state[1] @ root.T + shift)[0]
        new = fg["fg_y"]
        exact = 0.5 * jnp.log((old[:, 9] * old[:, 11]) / (new[:, 9] * new[:, 11]))
        if multiple_try:
            mass = fg["fg_pool"][:, 0]
            exact = jnp.log(mass + 1 / jnp.sqrt(new[:, 9] * new[:, 11])) - jnp.log(
                mass + 1 / jnp.sqrt(old[:, 9] * old[:, 11])
            )
        retained = decode(end[1] @ root.T + shift)[0]
        check = score(retained, c)
        return end, dict(
            take=fg["fg_accept"],
            valid=fg["fg_valid"],
            number=fg["fg_count"],
            delta_err=jnp.max(abs(exact - fg["fg_delta"])),
            score_err=jnp.max(abs(end[4] - check)),
            sky=jnp.all(c == end[5]),
            retained=retained,
        )

    start = (
        jax.random.PRNGKey(seed),
        z,
        lp,
        jnp.zeros_like(z),
        parts,
        c,
        jnp.asarray(0, jnp.int32),
    )
    final, log = jax.device_get(jax.jit(lambda s: jax.lax.scan(move, s, jnp.arange(steps)))(start))
    if (
        not np.all(log["valid"])
        or not np.all(log["sky"])
        or int(final[6]) != steps
        or not np.isfinite(log["retained"]).all()
        or np.max(log["delta_err"]) > 1e-8
        or np.max(log["score_err"]) > 1e-8
    ):
        raise ArithmeticError("Fixed-sky conditional check failed")
    np.testing.assert_allclose(
        log["retained"][..., :FIXED],
        np.broadcast_to(np.asarray(x)[:, :FIXED], (steps, len(x), FIXED)),
        rtol=0,
        atol=1e-12,
    )
    report = dict(
        multiple_try=multiple_try,
        skies=len(x),
        choices=candidates,
        iterations=steps,
        templates=columns,
        attempts=int(log["take"].size),
        accepted=int(log["take"].sum()),
        empty=int((log["number"] == 0).sum()),
        max_delta_identity=float(log["delta_err"].max()),
        max_rescore=float(log["score_err"].max()),
        elapsed=time.monotonic() - now,
        seed=seed,
        platform=jax.default_backend(),
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--multiple-try", action="store_true")
    run(**vars(p.parse_args()))
