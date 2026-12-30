"""Time moving projections at a common physical history and precision in the integrator."""

import time

import jax
import numpy as np

from projection.options import ANGLE_MAPS, COMPACT_ANGLES

from .measure import measured, save, snapshot
from .regime_cost import order

LABELS = ("native", "linear", "paired")
RECIPROCALS = ("packed", "inverse", "ordered")
LAYOUTS = RECIPROCALS + ("crossing", "medium", "short")
OLD_BLOCKS = ("packed", "ordered", "short", "blocks", "residual6", "residual4")
BLOCKS = ("packed", "ordered", "spin", "blocks", "residual6", "residual4")
# The recorded comparison schedule has twelve arms. Preserve its order on replay.
ANGULAR = ("response", "factored", "separate", "fused", "sweep", "combined")
OPTICAL = BLOCKS + ANGULAR
ANGLE_ONLY = BLOCKS + ANGULAR[:4]
COMPARISONS = (
    RECIPROCALS,
    LAYOUTS,
    BLOCKS,
    ANGLE_ONLY,
    OPTICAL,
    OLD_BLOCKS,
    OLD_BLOCKS + ANGULAR[:4],
    OLD_BLOCKS + ANGULAR,
)


def method(name):
    """A mixed residual is never labelled as a pure FP64 calculation."""
    return name if name in ("residual4", "residual6") else name + "64"


def build(
    ss,
    decode,
    table,
    maps,
    device,
    *,
    reciprocals=False,
    layouts=False,
    blocks=False,
    include_angles=False,
):
    from projection.angular import geometry
    from projection.debye_pair import coefficients, pack

    from .split_model import moving

    angles = jax.block_until_ready(geometry(ss))
    base = table[:2]
    pair, setup = measured(lambda: jax.device_put(coefficients(base[0]), device))
    contexts = dict(
        native=(base, angles, ()),
        linear=(base, (angles, maps), ()),
        paired=((*base, pair), (angles, maps), ()),
    )
    if reciprocals:
        blocked, pack_s = measured(jax.jit(pack), pair)
        contexts = {name: ((*base, blocked), (angles, maps), ()) for name in RECIPROCALS}
        setup += pack_s
    data = dict(setup_s=setup, bytes=pair.nbytes)
    if blocks:
        from projection.local import initial_values
        from projection.panels import PANELS, UNIT

        if layouts or not reciprocals:
            raise ValueError("Split polynomials require a dedicated packed control")
        # Encode every word from the same FP64 input.
        started = time.perf_counter()
        raw = coefficients(base[0], UNIT)
        build_s = time.perf_counter() - started
        contexts = {name: contexts[name] for name in BLOCKS[:2]}
        extra = data["panels"] = {}
        data.update(shared_coefficients_s=build_s)
        contexts["spin"] = contexts["ordered"]
        data["spin_radial"] = "ordered"
        for name in BLOCKS[3:]:
            tag = method(name)

            def prepare(tag=tag):
                if tag in PANELS:
                    nodes = PANELS[tag].encode(raw)
                else:
                    nodes = initial_values(base[0], tag)
                return jax.device_put(nodes, device)

            nodes, seconds = measured(prepare)
            contexts[name] = ((*base, nodes), (angles, maps), ())
            extra[name] = dict(bytes=nodes.nbytes, setup_s=seconds, dtype=str(nodes.dtype))
        del raw
    if layouts:
        from projection.local import initial_values

        if not reciprocals:
            raise ValueError("Use the packed control for a layout comparison")
        extra = data["panels"] = {}
        for name in LAYOUTS[len(RECIPROCALS) :]:
            nodes, seconds = measured(
                lambda tag=name + "64": jax.device_put(initial_values(base[0], tag), device)
            )
            contexts[name] = ((*base, nodes), (angles, maps), ())
            extra[name] = dict(bytes=nodes.nbytes, setup_s=seconds)
    if include_angles:
        if not blocks:
            raise ValueError("The combined probe requires the radial block control")
        from projection.spline_blocks import build as spline

        compact = spline(ss, maps.multipoles)
        for name in ANGULAR:
            if name in COMPACT_ANGLES:
                contexts[name] = (contexts["ordered"][0], (angles, compact), ())
            else:
                contexts[name] = contexts["ordered"]
        data["angular_radial"] = "ordered"
    calls = {}
    for dual in (False, True):
        for name in contexts:
            calls[dual, name] = moving(
                ss,
                decode,
                dual,
                factored=name != "native",
                radial=None
                if name in ("native", "linear")
                else method("ordered" if name in ANGULAR else name),
                angle=name if name in ANGLE_MAPS else None,
                response=dual and name == "response",
            )
    return contexts, calls, data


def compare(folder, log, x, recorded, prepare, project, target, secant, *, profile=None):
    """One setup then all six orderings with the same physical histories and sky angles."""
    contexts, calls, meta = project
    labels = tuple(contexts)
    if labels not in (LABELS, *COMPARISONS):
        raise ValueError("Require matched full-angle projection algorithms")
    if profile is not None and labels not in COMPARISONS:
        raise ValueError("The staged probe requires the packed FP64 baseline")
    info = log["tail_work"] = dict(start=time.time(), table=meta, labels=labels, cold={}, runs=[])
    scale = np.array(log["scales"][:6])
    for i, y in enumerate(x[:6]):
        h, t, bg, _, rows = prepare(y)
        elapsed = {}
        reference_pair = None
        for dual in (False, True):
            label = "dual" if dual else "value"
            args = (h, t, bg) if dual else (h[:1], t[:1], (bg[0], None, None))
            if i == 0:
                for name in labels:
                    r, cold = measured(calls[dual, name], *args, contexts[name])
                    info["cold"][label + "_" + name] = cold
                    del r
            runs = elapsed[label] = {}
            cache = {}
            for name in order(i, labels):
                (c, jac), wall = measured(calls[dual, name], *args, contexts[name])
                (parts, g), score = measured(target, rows, c, jac)
                if (
                    c.shape != (8, 4, 2509)
                    or parts.shape != (8, 4)
                    or np.any(np.asarray(c)[..., :2])
                ):
                    raise ValueError("Unexpected physical layout")
                if not dual and profile is not None and name == "packed":
                    reference_pair = c[:2]
                result = dict(rows=y, c=c, parts=parts, recorded=recorded[i])
                if dual:
                    if jac.shape != (6, 8, 4, 2509) or g.shape != (8, 27):
                        raise ValueError("Missing physical derivatives")
                    result.update(grad=g, secant=secant(rows, c, jac))
                    cache[name] = (np.asarray(jac), np.asarray(g)[:, :6] * scale)
                save(folder, f"tail_{label}_{name}_{i:03d}", **result)
                runs[name] = dict(projection_s=wall, score_s=score)
            if dual:
                jac_ref, g_ref = cache[labels[0]]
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
        if profile is not None:
            info.setdefault("stages", []).append(profile(i, h, t, bg, contexts, reference_pair))
        info["runs"].append(elapsed)
        snapshot(folder, log)
        print(
            "Moving projections" if labels in (BLOCKS, OPTICAL) else "FP64 optical projections",
            i + 1,
            [[round(v[n]["projection_s"], 4) for n in labels] for v in elapsed.values()],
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
    labels = tuple(report.get("labels", LABELS))
    if labels not in (LABELS, *COMPARISONS):
        raise ValueError("Invalid or missing radial comparison baseline")
    first, second = labels[:2]
    result = dict(cold=report["cold"], table=report["table"], labels=labels)
    if "stages" in report:
        rows = report["stages"]
        if len(rows) != 6 or labels not in COMPARISONS:
            raise ValueError("Invalid staged timing record")
        result["pair_stages"] = dict(
            median={k: float(np.median([r[k] for r in rows])) for k in rows[0] if k.endswith("_s")},
            max_Dl=max(r["max_Dl"] for r in rows),
            transfer_differences={
                k: max(r["transfer_differences"][k] for r in rows)
                for k in labels[1:]
                if k not in ANGULAR
            },
            records=rows,
        )
    for label in ("value", "dual"):
        keys = ["rows", "c", "parts", "recorded"] + (["secant", "grad"] if label == "dual" else [])
        rows = {
            name: records(folder, [f"tail_{label}_{name}_{i:03d}" for i in range(6)], keys)
            for name in labels
        }
        timings = {
            name: np.array([row[label][name]["projection_s"] for row in report["runs"]])
            for name in labels
        }
        stats = result[label] = {}
        for name, t in timings.items():
            if np.any(t <= 0) or not np.all(np.isfinite(t)):
                raise ArithmeticError("Invalid warm projection times")
            comparison = signals(rows[first], rows[name], np.array(log["scales"]), log["names"])
            stats[name] = dict(
                seconds=t.tolist(),
                median_s=float(np.median(t)),
                mean_s=float(t.mean()),
                **{
                    f"vs_{first}": comparison,
                    f"speedup_vs_{first}": float(np.median(timings[first] / t)),
                    f"speedup_vs_{second}": float(np.median(timings[second] / t)),
                },
                lowe_changes=int(
                    np.count_nonzero(
                        abs(rows[name]["parts"][:, 2] - rows[first]["parts"][:, 2]) > 1.0e-9
                    )
                ),
            )
            if label == "dual":
                stats[name]["max_relative_jacobian"] = max(
                    r[label][name]["jacobian"] for r in report["runs"]
                )
    return result
