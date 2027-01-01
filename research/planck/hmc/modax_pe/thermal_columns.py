"""Compare physical response columns on a common clock, including shifted phase lengths."""

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils.batching import jvp_stage
from research.planck.hmc.operator.device.coefficients import Grid, FIELDS

from .thermal_device_replay import compare
from .thermal_value_replay import KEYS


@jax.jit
def samples(z, dz):
    """Differentiate the installed interpolators at fixed log(a), with moving inputs."""
    t = jnp.linspace(-12.0, 0.0, 6145)

    def f(b, p):
        return jax.vmap(b.xe)(t), jax.vmap(b.Tm, in_axes=(0, None))(t, p)

    val, tan = jvp_stage(jax.vmap(f), z, dz)
    return tuple(jnp.concatenate((v[None], d)) for v, d in zip(val, tan, strict=True))


def counts(bg, name):
    values = getattr(bg, name + "_tab")
    grid = getattr(bg, "lna_" + name + "_tab")
    for tab in (grid, values):
        n = tab.arr.shape[-1]
        last, pad = map(np.asarray, (tab.lastnum, tab.padding_size))
        if np.any((last < 1) | (last >= n)) or np.any(last + pad != n - 1):
            raise ValueError("Invalid HyRex padding")
    np.testing.assert_array_equal(values.lastnum, grid.lastnum)
    np.testing.assert_array_equal(values.padding_size, grid.padding_size)
    return np.asarray(values.lastnum) + 1


def audit(errors, encode, left, right):
    for key in ("xe", "Tm"):
        a, b = (counts(v[0][0], key) for v in (left, right))
        delta = abs(a - b)
        record = errors.setdefault(key + "_lengths", dict(rows=0, changed=0, max_abs=0))
        record["rows"] += int(a.size)
        record["changed"] += int(np.count_nonzero(delta))
        record["max_abs"] = max(record["max_abs"], int(delta.max()))

    def fields(v):
        z, dz, _ = v
        return jax.block_until_ready((*samples(z, dz), *encode(z, dz)))

    a, b = map(fields, (left, right))
    grid = Grid()
    t = np.asarray(grid.knots())
    cut = np.minimum(a[4][0], b[4][0]).min(axis=-1)
    active = t[None, :] >= cut[:, None] - 4 / grid.rate
    for name, l, r in zip(("xe", "Tm", *KEYS), a, b, strict=True):
        compare(errors, name + "_value", l[0], r[0])
        compare(errors, name + "_columns", l[1:], r[1:])
        if name == "tables":
            for j, key in enumerate(FIELDS):
                if key not in ("OPACITY", "DRAG", "SOUND") and not key.startswith("RSA_"):
                    continue
                u, v = np.asarray(l[1:, ..., j]), np.asarray(r[1:, ..., j])
                scale = abs(v - u) / (1 + abs(u))
                if key.startswith("RSA_"):
                    scale = np.where(active[None], scale, 0.0)
                elif not np.isfinite(scale).all():
                    raise ArithmeticError("Non-finite response at a physical knot")
                col, row, ix = np.unravel_index(np.argmax(scale), scale.shape)
                rec = errors.setdefault("active_" + key, dict(scaled=-1.0))
                if scale[col, row, ix] > rec["scaled"]:
                    rec.update(
                        scaled=float(scale[col, row, ix]),
                        z=float(np.expm1(-t[ix])),
                        column=("omega_b", "omega_c", "h", "tau")[col],
                        reference=float(u[col, row, ix]),
                        trial=float(v[col, row, ix]),
                    )


def _field_errors(value, predicted, measured, changed, times):
    """Keep a small response separate from a large numerical discrepancy."""
    if not (value.shape == predicted.shape == measured.shape == (*changed.shape, times.size)):
        raise ValueError("Mismatched physical derivative shapes")
    difference = measured - predicted
    scaled = np.abs(difference) / (1 + np.abs(value))
    if not np.isfinite(scaled).all():
        raise ArithmeticError("Nonfinite finite-difference comparison")
    index = np.unravel_index(np.argmax(scaled), value.shape)
    norm = np.linalg.norm(predicted)
    result = dict(
        jvp_norm=float(norm),
        relative_l2=float(np.linalg.norm(difference) / norm) if norm else None,
        scaled_rms=float(np.mean(scaled**2) ** 0.5),
        scaled_max=float(scaled[index]),
        peak=dict(
            pair=int(index[0]),
            row=int(index[1]),
            redshift=float(np.expm1(-times[index[2]])),
            jvp=float(predicted[index]),
            secant=float(measured[index]),
            length_changed=bool(changed[index[:2]]),
        ),
    )
    for label, keep in (("same_length", ~changed), ("changed_length", changed)):
        if np.any(keep):
            denom = np.linalg.norm(predicted[keep])
            result[label] = dict(
                rows=int(keep.sum()),
                relative_l2=float(np.linalg.norm(difference[keep]) / denom) if denom else None,
                scaled_max=float(scaled[keep].max()),
            )
    return result


def secants(fn, pairs, encode):
    """Compare JVP and central differences on exactly the same physical knots.

    Keep the joint program for both sides of the stencil. Perturb both
    independent rows at once. Record changes in the HyRex table lengths
    without assuming matching lengths imply matching integration steps.
    """
    pairs = np.asarray(pairs)
    if pairs.ndim != 3 or pairs.shape[1:] != (2, 6) or not len(pairs):
        raise ValueError("Expected pairs of six cosmological inputs")
    scales = dict(omega_b=0.00015, omega_c=0.0012, h=0.006, tau=0.007)
    radii = (0.1, 0.025, 0.00625)
    grid = Grid()
    times = np.linspace(-12.0, 0.0, 6145)
    # The three padding knots precede the physical start at log(a) = -20.
    first = 3 + 8 * grid.rate
    span = slice(first, first + len(times))
    np.testing.assert_array_equal(np.asarray(grid.knots())[span], times)
    inputs = ("OPACITY", "DRAG", "SOUND")
    names = ("xe", "Tm", *inputs)

    def fields(rows):
        z, dz, _ = fn(jnp.asarray(rows), True)
        table = encode(z, dz)[0]
        chosen = [table[..., span, FIELDS.index(key)] for key in inputs]
        values = np.stack([np.asarray(t) for t in (*samples(z, dz), *chosen)])
        if values.shape != (len(names), 5, 2, len(times)) or not np.isfinite(values).all():
            raise ValueError("Incomplete, nonfinite or misordered physical response")
        lengths = np.stack([counts(z[0], k) for k in ("xe", "Tm")], axis=-1)
        if lengths.shape != (2, 2):
            raise ValueError("Invalid paired thermal table lengths")
        return values, lengths

    def evaluate(x):
        values, counts_by_row = zip(*(fields(pair) for pair in x), strict=True)
        return np.stack(values), np.stack(counts_by_row)

    outputs, lengths = evaluate(pairs)
    report = dict(pairs=len(pairs), step_scales=scales, radii=radii, columns={})
    for j, (key, scale) in enumerate(scales.items()):
        analytic = outputs[:, :, j + 1] * scale
        entries = []
        for radius in radii:
            shift = np.eye(6)[j] * (radius * scale)
            plus, high = evaluate(pairs + shift)
            minus, low = evaluate(pairs - shift)
            numerical = (plus[:, :, 0] - minus[:, :, 0]) / (2 * radius)
            changed = np.any((high != lengths) | (low != lengths), axis=-1)
            errors = dict(changed_rows=int(changed.sum()))
            for i, field in enumerate(names):
                errors[field] = _field_errors(
                    outputs[:, i, 0], analytic[:, i], numerical[:, i], changed, times
                )
            entries.append(errors)
        report["columns"][key] = entries
    return report
