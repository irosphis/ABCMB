"""Use finite-amplitude superhorizon variables without altering a physical source."""

import ast
from functools import lru_cache
import inspect
import math

import jax.numpy as jnp

from .hierarchy import compile_callback

# Fixed reference H0*sqrt(Omega_r)/c in inverse Mpc. This is a change
# of basis only. It is not substituted into the physical expansion.
RADIATION_RATE = 2.16e-6


def scale(time, k):
    """The metric keeps its normalization, the other active fields approach O(1) or zero."""
    return 1.0 + (RADIATION_RATE / k) ** 2 * jnp.exp(-2.0 * time)


def basis(values, d, *, undo=False):
    """Apply a diagonal similarity at fixed physical time to all derivative columns."""
    if values.shape[1:-1] != d.shape or values.shape[-1] < 2:
        raise ValueError("Need a scale per mode and per output time")
    factor = d[None, ..., None]
    fields = values[..., 1:]
    return jnp.concatenate((values[..., :1], fields / factor if undo else fields * factor), -1)


@lru_cache(None)
def condition(callback):
    """Map z=diag(1,D,...,D)y into the existing linear ABCMB callback.

    Evaluate F once on D y = (D z_0,z_1,...). Multiply frozen inputs
    by D as well. Divide only the metric equation by D. Add D'/D z
    to each scaled evolution equation before any change of clock.
    """
    f = ast.parse(inspect.getsource(callback)).body[0]
    unpack = f.body[0]
    out = f.body[-1]

    def unfold(value):
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            return unfold(value.left) + unfold(value.right)
        if not isinstance(value, ast.Tuple):
            raise TypeError("Expected static hierarchy tuples")
        return value.elts

    unpack.value = ast.Tuple(unfold(unpack.value), ast.Load())
    out.value = ast.Tuple(unfold(out.value), ast.Load())
    if not (
        isinstance(unpack, ast.Assign)
        and ast.unparse(unpack.targets[0]) == "y"
        and isinstance(unpack.value, ast.Tuple)
        and len(unpack.value.elts) == 103
        and isinstance(out, ast.Return)
        and isinstance(out.value, ast.Tuple)
        and len(out.value.elts) == 100
    ):
        raise ValueError("Conditioning requires the ABCMB pre-fluid system")
    ys = unpack.value.elts
    if any(ast.unparse(ys[i]) != f"y[{i}]" for i in range(100)):
        raise ValueError("Unexpected early hierarchy order")
    for i in (0, 100, 101, 102):
        ys[i] = ast.BinOp(ast.Name("_D", ast.Load()), ast.Mult(), ys[i])
    rows = out.value.elts
    rows[0] = ast.BinOp(rows[0], ast.Div(), ast.Name("_D", ast.Load()))
    for j in range(1, len(rows)):
        term = ast.parse(f"_rate*y[{j}]", mode="eval").body
        rows[j] = ast.BinOp(rows[j], ast.Add(), term)
    init = ast.parse(f"""
_inv = {RADIATION_RATE!r}/p[0]
_D = 1.0 + _inv*_inv*math.exp(-2.0*t)
_rate = 2.0/_D-2.0
""")
    f.body = init.body + f.body
    f.name += "_growth"
    return compile_callback(f.name, ast.unparse(ast.fix_missing_locations(f)), math=math)
