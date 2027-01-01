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
