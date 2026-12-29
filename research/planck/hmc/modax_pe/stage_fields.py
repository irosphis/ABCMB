"""Reuse the background, never the dynamical state, at repeated Rodas5P times."""

import ast
from functools import lru_cache
import inspect

import numpy as np

from .coupling import CHANNELS, eligible, operators
from .frozen import layout
from .hierarchy import compile_callback

# Coefficients, wave number, gate and the two frozen values. The first 25
# columns also supply the step-matrix tangent at c=0.
PARAMS = (0, 1, 9, 10)
WIDTH = CHANNELS + len(PARAMS)


def validate(times):
    if len(times) != 8 or times[0] != 0.0 or not np.all(np.asarray(times[5:]) == 1.0):
        raise ValueError("Expected three identical Rodas5P endpoint times")


class _Pack(ast.NodeTransformer):
    def visit_Subscript(self, node):
        if not isinstance(node.value, ast.Name) or not isinstance(node.slice, ast.Constant):
            raise ValueError("Expected literal indices")
        source, index = node.value.id, node.slice.value
        if source == "y":
            return node
        if source == "u" and 0 <= index < CHANNELS:
            offset = index
        elif source == "p" and index in PARAMS:
            offset = CHANNELS + PARAMS.index(index)
        else:
            raise ValueError(f"Missing stage input {ast.unparse(node)}")
        return ast.Subscript(ast.Name("p", ast.Load()), ast.Constant(offset), ast.Load())


@lru_cache(None)
def operators_at_time(split):
    """Keep the original baryon drag and frozen entries in both rate columns."""
    coeff, _ = operators(split)
    model = layout("early", True, split)
    unpack, *body = ast.parse(inspect.getsource(model.rhs)).body[0].body
    (pos,) = (i for i, s in enumerate(body[:-1]) if s.targets[0].id == "u")
    prefix = ast.parse(inspect.getsource(coeff)).body[0]
    if any(isinstance(x, ast.Name) and x.id == "y" for x in ast.walk(prefix)):
        raise ValueError("Cannot reuse state-dependent coefficients")
    # A rate uses the state of *this* stage and the time-dependent fields.
    # Make any future dependence on other inputs fail at generation time.
    program = [unpack, *body[pos + 1 :]]
    name = "rate_at_time_split" if split else "rate_at_time"
    lines = [f"def {name}(y,t,p):"]
    for stmt in program:
        lines.append("    " + ast.unparse(_Pack().visit(stmt)))
    rate = compile_callback(name, "\n".join(lines) + "\n")
    if rate.__code__.co_names:
        raise ValueError(f"Unexpected free inputs {rate.__code__.co_names}")
    return coeff, rate


def bind(plan, seed):
    """Build a writer for one direction on the early compact interval."""
    from modax import _precision
    from modax._codegen import tuple_store
    from modax._generated import _wrap
    from modax._numba_common import as_cuda_device
    from modax._sensitivity import make_tangent
    from modax._target import cuda

    if not eligible(plan):
        raise ValueError("Expected one tangent of the compact early interval")
    split = plan.system.rhs is layout("early", True, True).rhs
    coeff, rate = operators_at_time(split)
    n = plan.n
    fields = _wrap(plan, coeff, CHANNELS)
    field_tangent = make_tangent(fields, CHANNELS, n, plan.p_local)
    apply = as_cuda_device(rate)
    apply_tangent = make_tangent(apply, n, n, WIDTH)
    store = tuple_store(n)
    pack = tuple_store(CHANNELS)
    slots = np.asarray(PARAMS, dtype=np.int32)

    @cuda.jit(device=True)
    def write(s, z, t, p, out, pbuf, hseed, zero, data, delta, du):
        if s < 6:
            seed(0, p, pbuf, hseed)
            pack(fields(z, t, p), data, 0)
            field_tangent(delta[:CHANNELS], z, t, p, zero[:n], 0.0, pbuf)
            table = cuda.const.array_like(slots)
            for j in range(WIDTH - CHANNELS):
                data[CHANNELS + j] = p[table[j]]
                delta[CHANNELS + j] = pbuf[table[j]]
            if s == 0:
                for j in range(CHANNELS):
                    du[j] = delta[j]
        store(apply(z, t, data), out, 0)
        col = cuda.local.array(n, _precision.REAL_T)
        apply_tangent(col, z, t, data, z[n : 2 * n], 0.0, delta)
        for j in range(n):
            out[n + j] = col[j]

    return write
