"""Generate sparse state coefficients from the specialized ABCMB RHS.

For fixed time, upstream values, parameters and discrete regime, each
active row is affine in the state. Extract only its state matrix. The
time derivative and all parameter sensitivities still use Enzyme.
"""

import ast
import inspect
import math
from functools import lru_cache

import numpy as np

from .hierarchy import N, compile_callback


def _elements(expr):
    # compile_callback lowers a long tuple to a sum of small ones.
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _elements(expr.left) + _elements(expr.right)
    if isinstance(expr, ast.Tuple):
        return expr.elts
    raise TypeError("Expected a static tuple")


def _coefficients(expr, names):
    """Map original hierarchy columns to coefficient expressions. Fail closed."""

    def read(node):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "y"
        ):
            if (
                not isinstance(node.slice, ast.Constant)
                or type(node.slice.value) is not int
                or not 0 <= node.slice.value < N
            ):
                raise ValueError("Expected a constant hierarchy index")
            return {node.slice.value: "1.0"}
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if not any(
            isinstance(n, ast.Name) and (n.id in names or n.id == "y") for n in ast.walk(node)
        ):
            return {}
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return read(node.operand)
            if isinstance(node.op, ast.USub):
                return {j: f"(-{term})" for j, term in read(node.operand).items()}
        if isinstance(node, ast.IfExp):
            if read(node.test):
                raise ValueError("A hierarchy gate depends on the state")
            a, b = read(node.body), read(node.orelse)
            test = ast.unparse(node.test)
            return {
                j: f"({a.get(j, '0.0')} if {test} else {b.get(j, '0.0')})"
                for j in sorted(a.keys() | b.keys())
            }
        if isinstance(node, ast.BinOp):
            a, b = read(node.left), read(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                op = "+" if isinstance(node.op, ast.Add) else "-"
                return {
                    j: f"({a.get(j, '0.0')}{op}{b.get(j, '0.0')})"
                    for j in sorted(a.keys() | b.keys())
                }
            if isinstance(node.op, ast.Mult) and not (a and b):
                if a:
                    c = ast.unparse(node.right)
                    return {j: f"({x}*({c}))" for j, x in a.items()}
                c = ast.unparse(node.left)
                return {j: f"(({c})*{x})" for j, x in b.items()}
            if isinstance(node.op, ast.Div) and not b:
                c = ast.unparse(node.right)
                return {j: f"({x}/({c}))" for j, x in a.items()}
        raise ValueError(f"Unsupported or nonlinear state expression: {ast.unparse(node)}")

    return read(expr)


@lru_cache(None)
def extract(rhs):
    """Compile one scalar callback returning entries in row-major nonzero order."""
    active = rhs._abcmb_interval
    if tuple(sorted(set(active))) != active:
        raise ValueError("Expected the original active state order")
    columns = {j: i for i, j in enumerate(active)}
    fn = ast.parse(inspect.getsource(rhs)).body[0]
    *middle, last = fn.body
    if not isinstance(last, ast.Return):
        raise ValueError("Missing hierarchy output")
    rows = _elements(last.value)
    if len(rows) != len(active):
        raise ValueError("Hierarchy size mismatch")
    unpack = []
    if len(active) != N:
        first, *middle = middle
        if (
            not isinstance(first, ast.Assign)
            or len(first.targets) != 1
            or ast.unparse(first.targets[0]) != "y"
        ):
            raise ValueError("Missing hierarchy unpack")
        unpack = _elements(first.value)
        if len(unpack) != N:
            raise ValueError("Unexpected state mapping")
    elif active != tuple(range(N)):
        raise ValueError("Unexpected union state mapping")
    for i, node in enumerate(unpack):
        if i in columns:
            if ast.unparse(node) != f"y[{columns[i]}]":
                raise ValueError("The active state map is not an identity")
        elif any(isinstance(a, ast.Name) and a.id != "p" for a in ast.walk(node)):
            raise ValueError("A frozen state must be constant or an entry parameter")

    key = "matrix_" + fn.name
    lines = [f"def {key}(y,t,p,u):"]
    names = {}
    for stmt in middle:
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            raise ValueError("Expected a straight-line scalar program")
        name = stmt.targets[0].id
        if name in names or name == "y" or name.startswith("_jac_"):
            raise ValueError("Overlapping hierarchy temporary")
        terms = _coefficients(stmt.value, names)
        if terms:
            names[name] = {j: f"_jac_{name}_{j}" for j in terms}
            for j, term in terms.items():
                if j in columns:
                    lines.append(f"    {names[name][j]} = {term}")
        else:
            lines.append("    " + ast.unparse(stmt))
    coords = []
    values = []
    for i, row in enumerate(rows):
        terms = _coefficients(row, names)
        for j in sorted(terms.keys() & columns.keys()):
            coords.append((i, columns[j]))
            values.append(terms[j])
    lines.append("    return (" + ",".join(values) + ",)")
    return tuple(coords), compile_callback(key, "\n".join(lines) + "\n", math=math)


def packing(plan, structure):
    """Check every row and every write, including structural zeros."""
    coords, callback = extract(plan.system.rhs)
    if plan.pattern is None or plan.n != len(plan.pattern):
        raise ValueError("Expected the sparse interval pattern")
    declared = tuple((r, c) for r, cols in enumerate(plan.pattern) for c in cols)
    if coords != declared:
        raise ValueError("The scalar coefficients and declared pattern disagree")
    slots = tuple(int(structure.slot(i, j)) for i, j in coords)
    store = structure.store_slots()
    if (
        store is None
        or len(set(slots)) != len(slots)
        or sorted(slots) != sorted(int(x) for x in store if x >= 0)
    ):
        raise ValueError("Packed Jacobian stores must cover exactly the declared entries")
    return slots, callback


@lru_cache(None)
def colour_callback(rhs):
    """Create an untagged callback with the same body for a paired control."""
    if not hasattr(rhs, "_abcmb_interval"):
        raise ValueError("Expected a marked ABCMB interval for the control")
    name = "colour_" + rhs.__name__
    code = inspect.getsource(rhs).replace("def " + rhs.__name__ + "(", "def " + name + "(", 1)
    return compile_callback(name, code, math=math)


def writer(plan, structure, tangent, clear, lu_dtype):
    """Implement the private modax 0.9.0 write-negated-Jacobian contract."""
    from modax import _precision
    from modax._generated import _wrap
    from modax._target import consteval, cuda

    slots, callback = packing(plan, structure)
    matrix = _wrap(plan, callback, len(slots))
    n, width = plan.n, plan.p_local
    zero = np.zeros(max(n, width), dtype=_precision.REAL_NP)
    writes = tuple(enumerate(slots))

    @cuda.jit(device=True, inline="never", experimental_ast_transforms=True)
    def write_negated(y, t, p, lu, dT):
        seed = cuda.const.array_like(zero)
        clear(lu)
        tangent(dT, y, t, p, seed[:n], 1.0, seed[:width])
        entries = matrix(y, t, p)
        for i, slot in consteval(writes):
            lu[slot] = lu_dtype(-entries[i])

    return write_negated
