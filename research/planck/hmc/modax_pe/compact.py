"""Factor the flat scalar LCDM time table into eight fields and six constants.

All inputs come from ABCMB. The same scalar expressions run in Numba and
in a JAX round-trip check. Avoid expanding a 60-channel Hermite polynomial
and its time and parameter tangents inside each modax thread.
"""

import math

import jax
import jax.numpy as jnp

from .hierarchy import N, compile_callback, expressions

Q = (0.913201, 3.37517, 7.79184)
W = (0.0687359, 3.31435, 2.29911)
B = tuple(w * (1.0 + math.exp(-q)) for w, q in zip(W, Q, strict=True))


def compress(original, rate):
    """Original has layout [batch, time, 64] on the untrimmed ABCMB grid."""
    now = original[:, 20 * rate + 3]
    # Evaluate comoving densities in radiation domination. Recovering
    # them at a=1 can amplify cancellation in the h derivative of drag
    # by more than thirteen orders of magnitude at the first knot.
    early = original[:, 3]
    a0 = jnp.exp(-20.0)
    powers = jnp.array([a0, a0, a0 * a0, a0 * a0])
    densities = early[:, 10:14] * powers / (2.0 * early[:, 1:2] ** 2)
    norm = early[:, 21] * Q[0] * a0 * a0 / (early[:, 1] * B[0])
    ratio = Q[0] * jnp.sqrt((now[:, 1] / now[:, 6]) ** 2 - 1.0)
    constants = jnp.concatenate([densities, norm[:, None], ratio[:, None]], -1)
    t = (jnp.arange(original.shape[-2], dtype=original.dtype) - 3) / rate - 20.0
    g = original[..., 1]
    opacity = original[..., 3]
    grav = norm[:, None] * jnp.exp(-2.0 * t)
    rho = original[..., 17] / (2.0 * g * g * grav)
    # The sound speed and the logarithmic scattering-time derivative
    # can change sign. Use logs only for the positive clock and opacity.
    fields = jnp.stack(
        (
            jnp.log(original[..., 0]),
            jnp.log(g),
            jnp.log(opacity),
            original[..., 5],
            -original[..., 27] * g * g / (3.0 * opacity),
            rho,
            -2.0 * original[..., 37] - 1.0,
            (1.0 + original[..., 33]) / 3.0,
        ),
        -1,
    )
    return fields, constants


def pack(table, rate):
    """Differentiate the chart along the actual ABCMB parameter directions."""

    def fun(a):
        return compress(a, rate)

    if table.shape[0] == 1:
        return tuple(x[None] for x in fun(table[0]))
    values, tangents = jax.vmap(lambda t: jax.jvp(fun, (table[0],), (t,)), out_axes=(None, 0))(
        table[1:]
    )
    return tuple(jnp.concatenate((x[None], d)) for x, d in zip(values, tangents, strict=True))


def reconstruction(split_quotients=False):
    """Scalar row expressions for all fields in device.coefficients.FIELDS order."""
    # In a joint FP32 solve, avoid differentiating a denominator a*a
    # twice. The equivalent exp(-2*t) is finite throughout the grid.
    power = "math.exp(-2.*t)" if split_quotients else "a*a"
    op2 = "*" if split_quotients else "/"
    src = f"""
    a = math.exp(t)
    tau = math.exp(u[0])
    gg = math.exp(u[1])
    op = math.exp(u[2])
    snd = u[3]
    damp = u[4]
    rho = u[5]
    w = u[6]
    ca = u[7]
    aa = {power}
    fb = p[3]/a
    fc = p[4]/a
    fg = p[5]{op2}aa
    fr = p[6]{op2}aa
    ff = p[7]{op2}aa
    x2 = (p[8]*a)*(p[8]*a)
    hcoef = 2.*gg*gg
    visc = 8.*w*ca/(1.+w)
    pseudo = 5.-3.*ca*(1.+w)/w
    a00 = -3.*(ca-w)
    a01 = -(1.+w)*gg
    a10 = ca/(1.+w)*gg
    a11 = 3.*ca-1.
    a12 = -gg
    a21 = visc*gg
    a22 = -2.+3.*ca+pseudo-3.*gg/tau
"""
    for i, (q, b) in enumerate(zip(Q, B, strict=True)):
        src += f"""
    eps{i} = math.sqrt({q * q}+x2)
    den{i} = {b / (q * q)}*eps{i}
    mom{i} = {b / q}
    delta{i} = den{i}/rho
    theta{i} = mom{i}/((1.+w)*rho)
    shear{i} = {2.0 * b / 3.0}/(eps{i}*(1.+w)*rho)
    r{i} = x2/(eps{i}*eps{i})
"""
    out = ["tau", "gg", "gg/tau", "op", "(4./3.)*(fg/fb)*op", "snd"]
    out += [f"{q}*gg/eps{i}" for i, q in enumerate(Q)]
    out += ["hcoef", "hcoef*fb", "hcoef*fc", "hcoef*fg", "hcoef*fr"]
    out += [f"hcoef*ff*den{i}" for i in range(3)]
    out += ["hcoef*ff*rho", "gg*fb", "(4./3.)*gg*fg", "(4./3.)*gg*fr"]
    out += [f"gg*ff*mom{i}" for i in range(3)]
    out += [
        "gg*ff*rho*(1.+w)",
        "-.5/gg",
        "-1.5*(1.+damp)*op/(gg*gg*gg)",
        "-3.*damp*op/(gg*gg)",
        "3.*snd*op/(gg*gg)",
        "3.*op/gg",
    ]
    out += ["a00", "a01", "a10", "a11", "a12", "a21", "a22", "-.5*(1.+w)", ".5*visc"]
    # d ln(rho)/dt = -3(1+w) and d ln(rho+P)/dt = -3(1+ca).
    # The frozen momentum's diagonal correction is identically zero.
    for expr in (
        "(1.-3.*ca-r{b})*delta{b}",
        "a01*theta{b}",
        "a10*delta{b}",
        "0.",
        "a12*shear{b}",
        "a21*theta{b}",
        "(a22+1.+r{b}-3.*ca)*shear{b}",
    ):
        out += [expr.format(b=i) for i in range(3)]
    if len(out) != 60:
        raise ValueError("Incorrect field expansion")
    return src + "    u = (" + ", ".join(out) + ")\n"


def reduced_rhs(split_quotients=False):
    body, rows = expressions(split_quotients)
    name = "reduced_split" if split_quotients else "reduced"
    code = (
        f"def {name}(y, t, p, u):"
        + reconstruction(split_quotients)
        + body
        + "    return (\n        "
        + ",\n        ".join(rows)
        + "\n    )\n"
    )
    callback = compile_callback(name, code, math=math)
    callback._abcmb_interval = tuple(range(N))
    return callback


def reconstruct():
    return compile_callback(
        "rebuild", "def rebuild(t, p, u):" + reconstruction() + "    return u\n", math=jnp
    )
