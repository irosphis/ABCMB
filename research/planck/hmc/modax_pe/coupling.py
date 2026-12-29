"""Reuse D A at the start of an early ABCMB step without forming the matrix."""

import ast
from functools import lru_cache
import inspect
import math

from .affine import _elements
from .frozen import layout
from .hierarchy import N, compile_callback

CHANNELS = 25


def _degree(node, degrees):
    """Certify homogeneity in the reconstructed coefficients, after fixing k and the gate."""
    if isinstance(node, ast.Constant):
        return 0
    if isinstance(node, ast.Name):
        return degrees[node.id]
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        base = node.value.id
        bounds = {"p": 2, "u": CHANNELS, "y": N}
        if (
            base in bounds
            and isinstance(node.slice, ast.Constant)
            and 0 <= node.slice.value < bounds[base]
        ):
            return int(base == "u")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _degree(node.operand, degrees)
    if isinstance(node, ast.BinOp):
        a, b = (_degree(x, degrees) for x in (node.left, node.right))
        if isinstance(node.op, (ast.Add, ast.Sub)) and a == b:
            return a
        if isinstance(node.op, ast.Mult) and a + b <= 1:
            return a + b
        if isinstance(node.op, ast.Div) and b == 0:
            return a
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        if not any(
            _degree(x, degrees) for x in ast.iter_child_nodes(node) if isinstance(x, ast.expr)
        ):
            return 0
    if isinstance(node, ast.IfExp) and _degree(node.test, degrees) == 0:
        a, b = (_degree(x, degrees) for x in (node.body, node.orelse))
        if a == b:
            return a
    raise ValueError(f"Not homogeneous in the early background: {ast.unparse(node)}")


@lru_cache(None)
def operators(split):
    """Split the actual early RHS into a coefficient map and its linear action."""
    model = layout("early", True, split)
    if model.active != tuple(range(100)) or model.frozen != (100, 101):
        raise ValueError("Unexpected active or frozen moments")
    source = ast.parse(inspect.getsource(model.rhs)).body[0]
    unpack, *body, out = source.body
    (where,) = (i for i, s in enumerate(body) if ast.unparse(s.targets[0]) == "u")
    fields = _elements(body[where].value)
    if len(fields) != 60 or ast.unparse(unpack.targets[0]) != "y":
        raise ValueError("Expected the compact early reconstruction")
    # Only the first 25 channels can reach the early active matrix.
    prefix = "early_split" if split else "early"
    header = prefix + "_coefficients"
    program = [f"def {header}(y,t,p,u):"]
    program.extend("    " + ast.unparse(s) for s in body[:where])
    program.append("    return (" + ",".join(map(ast.unparse, fields[:CHANNELS])) + ")")
    coeff = compile_callback(header, "\n".join(program) + "\n", math=math)

    # Multiplication by an increment has no entries in the frozen slots.
    # Preserve their complete values and sensitivities in the original RHS.
    action = prefix + "_coupling"
    increment = [f"y[{i}]" for i in range(100)] + ["0.0"] * (N - 100)
    lines = [f"def {action}(y,p,u):", "    y=(" + ",".join(increment) + ")"]
    degrees = {}
    for stmt in body[where + 1 :]:
        name = stmt.targets[0].id
        degrees[name] = _degree(stmt.value, degrees)
        lines.append("    " + ast.unparse(stmt))
    rows = _elements(out.value)
    # The baryon Hubble drag -theta_b is the sole background-independent
    # term. Eliminate it symbolically to avoid subtracting two large values.
    if len(rows) != 100 or ast.unparse(rows[3]) != "k2 * u[5] * y[2] - y[3] + u[4] * slip":
        raise ValueError("Unexpected baryon row")
    rows[3].left = rows[3].left.left
    if any(_degree(row, degrees) != 1 for row in rows):
        raise ValueError("Expected a linear background response in every row")
    lines.append("    return (" + ",".join(map(ast.unparse, rows)) + ")")
    return coeff, compile_callback(action, "\n".join(lines) + "\n")


@lru_cache(None)
def nested_callback(rhs):
    """Preserve the direct matrix on an unshared control with a distinct kernel cache key."""
    name = "nested_" + rhs.__name__
    source = inspect.getsource(rhs).replace("def " + rhs.__name__ + "(", "def " + name + "(", 1)
    control = compile_callback(name, source, math=math)
    control._abcmb_interval = rhs._abcmb_interval
    return control


@lru_cache(None)
def repeated_control(rhs):
    """Give the unshared stage-field writer a distinct callback and cache key."""
    if not any(rhs is layout("early", True, s).rhs for s in (True, False)):
        raise ValueError("Unexpected early callback")
    name = "repeat_" + rhs.__name__
    source = inspect.getsource(rhs).replace("def " + rhs.__name__ + "(", "def " + name + "(", 1)
    control = compile_callback(name, source, math=math)
    control._abcmb_interval = rhs._abcmb_interval
    control._abcmb_repeat = rhs
    return control


def _base(plan):
    rhs = plan.system.rhs
    return getattr(rhs, "_abcmb_repeat", rhs)


def eligible(plan):
    """This reduced representation is for one physical direction on the fixed k grid."""
    if plan.ns != 1 or plan.n != 100 or plan.n_dp != 11 or plan.m != 8 or plan.n2:
        return False
    return any(_base(plan) is layout("early", True, split).rhs for split in (False, True))


def response(plan, seed):
    """Create the step-wise derivative and increment action shared by both schedules."""
    from modax._generated import _wrap
    from modax._numba_common import as_cuda_device
    from modax._sensitivity import make_tangent
    from modax._target import cuda
    from modax._codegen import tuple_store

    if not eligible(plan):
        raise ValueError("Expected one tangent of the compact early interval")
    split = _base(plan) is layout("early", True, True).rhs
    coeff, action = operators(split)
    n, width = plan.n, plan.p_local
    derivative = make_tangent(_wrap(plan, coeff, CHANNELS), CHANNELS, n, width)
    apply = as_cuda_device(action)
    store = tuple_store(n)

    @cuda.jit(device=True)
    def prepare(du, y, t, p, pbuf, hseed, zero):
        # reader.segment supplies zero directions for k and the fixed gate.
        seed(0, p, pbuf, hseed)
        derivative(du, y, t, p, zero[:n], 0.0, pbuf)

    return prepare, apply, store


def bind(plan, seed, solve_local, lu_dtype):
    from modax import _precision
    from modax._target import cuda

    prepare, apply, store = response(plan, seed)
    n = plan.n

    @cuda.jit(device=True)
    def solve(lu, ipiv, rhs, k_stages, s, work, y, p, t, pbuf, hseed, du):
        solve_local(lu, ipiv, rhs)
        # The primal block of work is dead once the state solve finishes.
        store(apply(rhs, p, du), work, 0)
        for j in range(n):
            k_stages[s, j] = _precision.REAL_NP(rhs[j])
            rhs[j] = lu_dtype(work[n + j] + work[j])
        solve_local(lu, ipiv, rhs)
        for j in range(n):
            k_stages[s, n + j] = _precision.REAL_NP(rhs[j])

    return prepare, solve
