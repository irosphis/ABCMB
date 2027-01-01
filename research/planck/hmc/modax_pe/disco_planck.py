"""DISCO reference on the same B=8 inputs as the independent ABCMB precision processes."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .measure import begin, digest, measured, save, snapshot


def reference_gathers():
    """Adapt the two explicitly bounded DISCO-CMB 1.1 gathers to JAX 0.8.

    Only this process imports the reference. Leave jax.numpy itself untouched.
    """
    from importlib.metadata import version
    from inspect import signature

    if "wrap_negative_indices" in signature(jnp.take_along_axis).parameters:
        return "native"
    if version("disco-cmb") != "1.1.0" or jax.__version__ != "0.8.1":
        raise RuntimeError("Unaudited reference or JAX release")
    from discocmb.transfer import _lensing_potential, _resample

    class Bounded:
        def __getattr__(self, key):
            return getattr(jnp, key)

        @staticmethod
        def take_along_axis(*args, **kwargs):
            if "wrap_negative_indices" in kwargs:
                if (
                    kwargs.pop("wrap_negative_indices") is not False
                    or kwargs.get("mode") != "promise_in_bounds"
                ):
                    raise ValueError("Unrecognized gather contract")
            return jnp.take_along_axis(*args, **kwargs)

    _resample.jnp = _lensing_potential.jnp = Bounded()
    return "omit wrap_negative_indices=False on in-bounds gathers"


def check_limber(grid):
    starts, weights = grid.operators.limber_weights
    width = weights.shape[1]
    if np.min(starts) < 0 or np.max(starts) + width > len(grid.layout.k_lensing):
        raise ValueError("A Limber gather would be outside the wave grid")


def value_point(rows, z):
    """DISCO receives the reionization midpoint from the ABCMB thermal solve."""
    n = len(rows)
    if rows.shape != (n, 27) or z.shape != (n,) or not np.all((z > 0) & (z < 50)):
        raise ValueError("Missing or invalid physical reionization midpoint")
    point = np.array(rows[:, :6], copy=True)
    point[:, 3] = z
    return point


def physical(rows, z, dz):
    """Map six physical directions to DISCO inputs. The supplied midpoint is shared across codes."""
    n = len(rows)
    point = value_point(rows, z)
    if dz.shape != (n, 4) or not np.isfinite(dz).all() or np.any(dz[:, 3] <= 0):
        raise ValueError("Unexpected optical-depth inverse")
    directions = np.broadcast_to(np.eye(6)[:, None, :], (6, n, 6)).copy()
    directions[:4, :, 3] = dz.T
    return point, directions


def columns(fn, values, seeds):
    """One JVP per active coordinate, shared by the independent cosmologies."""
    return jax.vmap(lambda *d: jax.jvp(fn, values, d), out_axes=(None, 0))(*seeds)


def integrate(waves, a, point, dirs=None, *, split=False):
    from disco_reference import WEIGHTS, LineOfSightSources, cosmology
    from discoeb import solve_eb

    def eb(x):
        return solve_eb(
            [cosmology(row) for row in x],
            waves,
            a,
            extra=[LineOfSightSources],
            keep=[LineOfSightSources.keep],
            error_weights=WEIGHTS,
            split_derivatives=split,
        )

    if dirs is None:
        return eb(point), None
    return columns(eb, (point,), (dirs[:4],))


def optics(grid, point, dirs, src, dsrc, pairs=True):
    from disco_reference import project

    def sky(x, s):
        return project(grid, x, s).astype(jnp.float64)

    if dirs is None:
        return sky(point, src), None

    def segment(inputs):
        x, s, dx, ds = inputs
        ds = jnp.concatenate((ds, jnp.zeros_like(ds[:2])))
        return columns(sky, (x, s), (dx, ds))

    if not pairs:
        return segment((point, src, dirs, dsrc))

    # Keep all derivatives together, with only two skies' projection workspace live.
    def dots(v):
        return v.reshape(v.shape[0], -1, 2, *v.shape[2:]).swapaxes(0, 1)

    c, jac = jax.lax.map(
        segment,
        (point.reshape(-1, 2, 6), src.reshape(-1, 2, *src.shape[1:]), dots(dirs), dots(dsrc)),
    )
    return c.reshape(len(point), 4, -1), jac.swapaxes(0, 1).reshape(6, len(point), 4, -1)


def read(archive, i):
    with np.load(archive / f"full_{i:03d}.npz", allow_pickle=False) as f:
        rows = f["rows"]
        point, dirs = physical(rows, f["z_reion"], f["dz_reion"])
        return rows, point, dirs, f["recorded"]


def initialize(out, name):
    import modax
    import disco_reference  # noqa: F401  # load the CMB modules before checking gathers

    from .step_limit import describe

    if describe()["max_step"] is not None:
        raise ValueError("The reference requires unmodified modax")
    modax.set_precision("single")
    packages = ("disco-eb", "disco-cmb", "modax-solvers", "numba-enzyme-cuda", "clipy-like")
    log = begin(out, name, packages)
    log["gathers"] = reference_gathers()
    log.update(kernel=describe(), precision=modax.precision)
    return log


def reference_grid(out, log, abc, names):
    from disco_reference import Grid, cosmology

    fid = cosmology(np.array([0.02237, 0.12, 0.674, 7.67, np.log(21.0), 0.9649]))
    grid, setup = measured(lambda: Grid.from_fiducial(fid, extrapolate_above=1.2))
    check_limber(grid)
    log.update(
        names=names,
        batch=abc["batch"],
        input_sha256=abc["input_sha256"],
        rounds=abc["rounds"],
        setup_s=setup,
        modes=len(grid.k_values),
        times=len(grid.a_save),
        transfer_modes=len(grid.k_fine),
        ell_nodes=len(grid.ells),
        lmax=int(grid.ells[-1]),
        ode="LCDM_MNU with RSA=1 and CMB weights",
        components=abc["components"],
        lens_reconstruction=False,
        operator_MiB=sum(a.nbytes for a in jax.tree.leaves(grid)) / 2**20,
    )
    print("DISCO grid", log["modes"], log["times"], log["operator_MiB"], setup, flush=True)
    snapshot(out, log)
    save(out, "grid", k=grid.k_values, a=grid.a_save)

    return grid


def run(args):
    from lowe_force import LowEForce
    from score import make_force, pullback
    from target import build_target

    log = initialize(args.out, "disco")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, scale, score, _ = build_target(args.data, spec)
    force = make_force(score)
    guide = LowEForce.read(args.data, names)
    abc = json.loads((args.abc / "summary.json").read_text())
    n = abc["completed"]
    if n < 2 or abc["names"] != names or abc["name"] != "double" or abc["batch"] != 8:
        raise ValueError("Expected the matched double precision input record")
    np.testing.assert_array_equal(abc["scales"], scale)
    with np.load(args.abc / "waves.npz", allow_pickle=False) as f:
        waves = f["k"]
    if waves.shape != (200,) or digest(waves) != abc["wave_sha256"]:
        raise ValueError("Unexpected ABCMB wave grid")
    data = [read(args.abc, i) for i in range(n)]
    if digest(np.stack([x[0] for x in data])) != abc["input_sha256"]:
        raise ValueError("Changed posterior rows")
    log.update(
        scales=np.asarray(scale).tolist(),
        supplied="ABCMB midpoint and four physical columns",
        split_derivatives=args.split,
    )
    grid = reference_grid(args.out, log, abc, names)

    @jax.jit
    def sources(point, dirs):
        return integrate(grid.k_values, grid.a_save, point, dirs, split=args.split)

    @jax.jit
    def projection(g, point, dirs, src, dsrc):
        return optics(g, point, dirs, src, dsrc, pairs=not args.wide_projection)

    @jax.jit
    def evaluation(x, c, jac):
        if jac is None:
            return score(x, c), None
        parts, gx, gc = force(x, c)
        return parts, pullback(gx, gc, jac)

    @jax.jit
    def secant(x, c, jac):
        return pullback(*guide.kick(x, c), jac)

    log["projection_batch"] = {"value": 8, "dual": 8 if args.wide_projection else 2}
    dual_only = getattr(args, "dual_only", False)
    if dual_only:
        log["scope"] = "native response only"
    for dual in (True,) if dual_only else (False, True):
        label = "dual" if dual else "value"
        length = n if dual else len(abc["forwards"]) // 2
        stage = log["calls"][label] = []
        for i, (rows, inputs, directions, anchor) in enumerate(data[:length]):
            x, point, dirs = jax.block_until_ready(
                jax.device_put((rows, inputs, directions if dual else None))
            )
            started = time.time()
            timer = time.perf_counter()
            (src, dsrc), ode = measured(sources, point, dirs)
            (c, jac), los = measured(projection, grid, point, dirs, src, dsrc)
            (parts, grad), ll = measured(evaluation, x, c, jac)
            elapsed = time.perf_counter() - timer
            stop = time.time()
            if c.shape != (len(rows), 4, 2509) or parts.shape != (len(rows), 4):
                raise ArithmeticError("Unexpected projected spectra or likelihood")
            if any(
                v.devices() != {jax.devices()[0]}
                for v in jax.tree.leaves((src, dsrc, c, jac, parts, grad))
            ):
                raise RuntimeError("Non-GPU result")
            if not all(
                bool(jnp.isfinite(v).all())
                for v in jax.tree.leaves((src, dsrc, c, jac, parts, grad))
            ):
                raise ArithmeticError("Nonfinite solver or score")
            entry = dict(
                start=started,
                end=stop,
                total_s=elapsed,
                evolution_s=ode,
                projection_s=los,
                score_s=ll,
                peak_bytes=jax.devices()[0].memory_stats()["peak_bytes_in_use"],
            )
            values = dict(rows=rows, recorded=anchor, c=c, parts=parts, point=inputs)
            if dual:
                if jac.shape != (6, len(rows), 4, 2509):
                    raise ValueError("Missing physical derivatives")
                values.update(grad=grad, secant=secant(x, c, jac), dirs=directions)
                if i == 0:
                    for j in (0, 4):
                        save(args.out, f"columns_{j}", jac=jac[:, j : j + 4])
            save(args.out, f"{label}_{i:03d}", **values)
            stage.append(entry)
            snapshot(args.out, log)
            if i < 3 or (i + 1) % 8 == 0:
                print(
                    "DISCO",
                    label,
                    i + 1,
                    length,
                    round(ode, 5),
                    round(los, 5),
                    round(elapsed, 5),
                    flush=True,
                )
            del src, dsrc, c, jac, parts, grad, values
    log["end"] = time.time()
    snapshot(args.out, log)

    if dual_only:
        return

    # Same wave inputs as ABCMB. These extra source arrays do not feed the native projector.
    @jax.jit
    def matched(point, dirs):
        return integrate(waves, grid.a_save, point, dirs, split=args.split)

    log["common_grid"] = {"modes": len(waves), "wave_sha256": digest(waves)}
    for dual in (False, True):
        times = []
        for i, (_, inputs, directions, _) in enumerate(data[:6]):
            point, dirs = jax.block_until_ready(
                jax.device_put((inputs, directions if dual else None))
            )
            (src, dsrc), elapsed = measured(matched, point, dirs)
            if src.shape != (8, 7, 200, len(grid.a_save)) or not all(
                bool(jnp.isfinite(v).all()) for v in jax.tree.leaves((src, dsrc))
            ):
                raise ArithmeticError("Invalid common-wave comparison")
            if dual and dsrc.shape != (4, *src.shape):
                raise ValueError("Missing source directions")
            times.append(elapsed)
            del src, dsrc
        label = "dual" if dual else "value"
        log["common_grid"][label] = times
        snapshot(args.out, log)
        print("Common wave grid", label, times, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("abc", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--wide-projection", action="store_true")
    p.add_argument(
        "--dual-only",
        action="store_true",
        help="Skip value-only calls and the unused 200-wave control for a same-device gradient comparison",
    )
    p.add_argument("--split", action="store_true")
    run(p.parse_args())
