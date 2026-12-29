"""A smooth, parameter-independent transition from scale factor to log scale factor."""

import ast
import inspect
import math
from functools import lru_cache

import jax.numpy as jnp

from .hierarchy import compile_callback

# One fixed chart for every cosmology. The log-time step stretches by less
# than 1% at a >= 1.e-4 / sqrt(1.01**2 - 1). No new physical approximation.
PIVOT = 1.0e-4


# Reference matter-radiation equality. It defines units for the numerical
# coordinate. The background supplied to the physical equations is untouched.
EQUALITY = 1.0 / 3400.0


def coordinate(x, axis="radiation"):
    """Dimensionless radiation or log conformal time at fixed ln(a)."""
    if axis == "horizon":
        z = jnp.exp(x) / EQUALITY
        return jnp.log(z / (1.0 + jnp.sqrt(1.0 + z)))
    if axis != "radiation":
        raise ValueError("Use radiation or horizon time")
    return jnp.arcsinh(jnp.exp(x) / PIVOT)


def transform(tab, axis="radiation"):
    """Store the original values and tangents with Hermite slopes d/ds instead of d/dx."""
    n = (tab.shape[-1] - 1) // 2
    if tab.ndim != 4 or tab.shape[-1] != 2 * n + 1 or not n:
        raise ValueError("Expected Hermite knots with equally many values and slopes")
    x = tab[..., :1]
    if axis == "horizon":
        u = jnp.sqrt(1.0 + jnp.exp(x) / EQUALITY)
        dx_ds = 2.0 * u / (u + 1.0)
    else:
        dx_ds = jnp.sqrt(1.0 + (PIVOT * jnp.exp(-x)) ** 2)
    return jnp.concatenate(
        (coordinate(x, axis), tab[..., 1 : n + 1], tab[..., n + 1 :] * dx_ds), -1
    )


def sinh_expression(degree):
    """Positive nested series on 0 <= s <= 11, with no small factorial constants."""
    if degree not in (37, 49):
        raise ValueError("Use one of the two bounded series")
    value = "1.0"
    for power in range(degree, 2, -2):
        value = f"(1.0+_s2*{1.0 / (power * (power - 1))!r}*{value})"
    return f"t*{value}"


@lru_cache(None)
def reparameterize(callback, *, degree=None, axis="radiation"):
    """Inline the exact chain rule before modax and Enzyme specialize the scalar RHS.

    The original source is a tuple, possibly a sum of static tuple blocks.
    The time factor has no state dependence, so the sparsity mask is unchanged.
    """
    f = ast.parse(inspect.getsource(callback)).body[0]
    if not isinstance(f, ast.FunctionDef) or [a.arg for a in f.args.args] != ["y", "t", "p", "u"]:
        raise TypeError("Expected a generated ABCMB RHS")

    def scaled(expr):
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            return ast.BinOp(scaled(expr.left), ast.Add(), scaled(expr.right))
        if not isinstance(expr, ast.Tuple):
            raise TypeError("Expected explicit equation rows")
        return ast.Tuple(
            [ast.BinOp(ast.Name("_factor", ast.Load()), ast.Mult(), v) for v in expr.elts],
            ast.Load(),
        )

    if axis not in ("radiation", "horizon"):
        raise ValueError("Expected a physical time chart")
    f.name += "_" + axis
    f.body[-1].value = scaled(f.body[-1].value)
    # Keep t in the original physical units inside the RHS. The new
    # argument is s. All factors are finite across the physical table.
    # numba-enzyme-cuda 0.5.0 does not differentiate __nv_sinhf.
    # Use the direct CPU implementation as a control. On CUDA, avoid
    # subtracting exp(-s) from exp(s) near the first radiation-era knot.
    if degree is not None:
        f.name += f"_p{degree}"
    hyperbolic = "math.sinh(t)" if degree is None else sinh_expression(degree)
    init = ast.parse(f"""
_s2=t*t
_sinh = {hyperbolic}
_factor = math.sqrt(1.0 + _sinh*_sinh) / _sinh
t = math.log({PIVOT!r}*_sinh)
""")
    if axis == "horizon":
        init = ast.parse(f"""
_r = math.exp(t)
_factor = 2.0*(_r+1.0)/(_r+2.0)
t = math.log({EQUALITY!r}*_r*(_r+2.0))
""")
    f.body = init.body + f.body
    return compile_callback(f.name, ast.unparse(ast.fix_missing_locations(f)), math=math)
