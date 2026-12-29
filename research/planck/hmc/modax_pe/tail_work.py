"""Reuse each physical history to time changes to the complete moving FP64 projection."""

import time

import jax
import numpy as np

from .measure import measured, save, snapshot
from .regime_cost import order


LABELS = ("native", "linear", "paired")


def build(ss, decode, table, maps, device):
    from projection.angular import geometry
    from projection.debye_pair import coefficients
    from .split_model import moving

    angles = jax.block_until_ready(geometry(ss))
    base = table[:2]
    pair, setup = measured(lambda: jax.device_put(coefficients(base[0]), device))
    contexts = dict(
        native=(base, angles, ()),
        linear=(base, (angles, maps), ()),
        paired=((*base, pair), (angles, maps), ()),
    )
    calls = {}
    for dual in (False, True):
        for name in LABELS:
            calls[dual, name] = moving(
                ss,
                decode,
                dual,
                factored=name != "native",
                radial="paired64" if name == "paired" else None,
            )
    return contexts, calls, dict(setup_s=setup, bytes=pair.nbytes)


def compare(folder, log, x, recorded, prepare, project, target, secant):
    """One setup then all six orderings with the same physical histories and sky angles."""
    contexts, calls, meta = project
    info = log["tail_work"] = dict(start=time.time(), table=meta, cold={}, runs=[])
    scale = np.array(log["scales"][:6])
    for i, y in enumerate(x[:6]):
        h, t, bg, _, rows = prepare(y)
        elapsed = {}
        for dual in (False, True):
            label = "dual" if dual else "value"
            args = (h, t, bg) if dual else (h[:1], t[:1], (bg[0], None, None))
            if i == 0:
                for name in LABELS:
                    r, cold = measured(calls[dual, name], *args, contexts[name])
                    info["cold"][label + "_" + name] = cold
                    del r
            runs = elapsed[label] = {}
            cache = {}
            for name in order(i, LABELS):
                (c, jac), wall = measured(calls[dual, name], *args, contexts[name])
                (parts, g), score = measured(target, rows, c, jac)
                if (
                    c.shape != (8, 4, 2509)
                    or parts.shape != (8, 4)
                    or np.any(np.asarray(c)[..., :2])
                ):
                    raise ValueError("Unexpected physical layout")
                result = dict(rows=y, c=c, parts=parts, recorded=recorded[i])
                if dual:
                    if jac.shape != (6, 8, 4, 2509) or g.shape != (8, 27):
                        raise ValueError("Missing physical derivatives")
                    result.update(grad=g, secant=secant(rows, c, jac))
                    cache[name] = (np.asarray(jac), np.asarray(g)[:, :6] * scale)
                save(folder, f"tail_{label}_{name}_{i:03d}", **result)
                runs[name] = dict(projection_s=wall, score_s=score)
            if dual:
                jac_ref, g_ref = cache["native"]
                for name, (jac, g) in cache.items():

                    def relative(value, ref):
                        den = np.linalg.norm(ref, axis=-1)
                        if not np.all(np.isfinite(value)) or np.any(den <= 0):
                            raise ArithmeticError("Invalid derivative comparison")
                        return float(np.max(np.linalg.norm(value - ref, axis=-1) / den))

                    runs[name].update(
                        jacobian=relative(jac.reshape(6, 8, -1), jac_ref.reshape(6, 8, -1)),
                        force=relative(g, g_ref),
                    )
        info["runs"].append(elapsed)
        snapshot(folder, log)
        print(
            "FP64 optical projections",
            i + 1,
            [[round(v[n]["projection_s"], 4) for n in LABELS] for v in elapsed.values()],
            flush=True,
        )
    info["end"] = time.time()
    snapshot(folder, log)


def summarize(folder, log):
    from .compare_disco import records
    from .compare_pipeline import signals

    report = log["tail_work"]
    if len(report["runs"]) != 6 or report["end"] <= report["start"]:
        raise ValueError("Incomplete paired-Debye audit")
    result = dict(cold=report["cold"], table=report["table"])
    for label in ("value", "dual"):
        keys = ["rows", "c", "parts", "recorded"] + (["secant", "grad"] if label == "dual" else [])
        rows = {
            name: records(folder, [f"tail_{label}_{name}_{i:03d}" for i in range(6)], keys)
            for name in LABELS
        }
        timings = {
            name: np.array([row[label][name]["projection_s"] for row in report["runs"]])
            for name in LABELS
        }
        stats = result[label] = {}
        for name, t in timings.items():
            if np.any(t <= 0) or not np.all(np.isfinite(t)):
                raise ArithmeticError("Invalid warm projection times")
            vs_native = signals(rows["native"], rows[name], np.array(log["scales"]), log["names"])
            stats[name] = dict(
                seconds=t.tolist(),
                median_s=float(np.median(t)),
                mean_s=float(t.mean()),
                vs_native=vs_native,
                speedup_vs_native=float(np.median(timings["native"] / t)),
                speedup_vs_linear=float(np.median(timings["linear"] / t)),
                lowe_changes=int(
                    np.count_nonzero(
                        abs(rows[name]["parts"][:, 2] - rows["native"]["parts"][:, 2]) > 1.0e-9
                    )
                ),
            )
            if label == "dual":
                stats[name]["max_relative_jacobian"] = max(
                    r[label][name]["jacobian"] for r in report["runs"]
                )
    return result
