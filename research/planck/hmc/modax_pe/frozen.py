"""Compile an ABCMB interval containing only dynamical states.

A vanishing equation makes the value at entry a constant parameter of
every remaining equation. Its tangent at entry must travel with it.
"""

import ast
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .hierarchy import N, compile_callback, dependencies, expressions


@dataclass(frozen=True)
class Layout:
    active: tuple
    frozen: tuple
    pattern: object
    rhs: object


def evolving(source):
    """Omit only rows with an explicit zero gate in the specialized RHS."""
    body = ast.parse(source).body[0].body
    zero = {
        stmt.targets[0].id
        for stmt in body[:-1]
        if isinstance(stmt.value, ast.Constant) and stmt.value.value == 0
    }

    def disabled(expr):
        return (
            isinstance(expr, ast.BinOp)
            and isinstance(expr.op, ast.Mult)
            and isinstance(expr.left, ast.Name)
            and expr.left.id in zero
        )

    return tuple(i for i, expr in enumerate(body[-1].value.elts) if not disabled(expr))


def system_key(phase, *, early, late):
    """Choose one reusable early specialization for the two pre-fluid regimes."""
    if phase == "horizon" and early:
        return phase
    if phase in (0, 1) and early:
        return "early"
    if phase in (2, 3) and late:
        return phase
    return None


def thread_limit(key, compact, width, budget):
    """Choose the direction grouping from the active system, independent of physical values."""
    if not budget:
        return width
    if width is not None or type(budget) is not int or budget < 2:
        raise ValueError("Choose either a fixed width or a positive sensitivity state budget")
    n = N if key is None else len(layout(key, compact).active)
    return max(1, budget // n - 1)


# Locations of F, G, massless and the three massive neutrino hierarchies.
# This projection is exclusive to the optional pre-observation interval.
HORIZON_LMAX = 6
HORIZON_ROWS = tuple(range(4)) + tuple(
    first + ell for first in (4, 17, 28, 46, 64, 82) for ell in range(HORIZON_LMAX + 1)
)


@lru_cache(None)
def layout(phase, compact, split_quotients=False):
    if phase not in (0, 1, 2, 3, "early", "horizon"):
        raise ValueError("Use a fixed physical interval")
    setup, rows = expressions(split_quotients)
    # The static phase specifies exactly the gates in the hierarchy.
    if phase == "horizon":
        flags = {"rsa": False, "fluid": False, "ufa": False}
    elif phase == "early":
        # The first two regimes differ only by the UFA switch. One
        # compiled kernel can serve both. Rows 100..102 are stationary
        # on both sides. h' and eta' still read their entry values.
        flags = {"rsa": False, "fluid": False}
    else:
        flags = {"rsa": phase == 3, "ufa": phase >= 1, "fluid": phase >= 2}

    class Specialize(ast.NodeTransformer):
        def visit_Assign(self, node):
            if phase == "early" and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in flags:
                    node.value = ast.Constant(flags[name])
                elif name == "ufa":
                    node.value = ast.parse("region == 1.0", mode="eval").body
            return self.generic_visit(node)

        def visit_IfExp(self, node):
            if isinstance(node.test, ast.Name) and node.test.id in flags:
                return self.visit(node.body if flags[node.test.id] else node.orelse)
            if (
                isinstance(node.test, ast.BoolOp)
                and isinstance(node.test.op, ast.Or)
                and all(isinstance(v, ast.Name) and v.id in flags for v in node.test.values)
            ):
                flag = any(flags[v.id] for v in node.test.values)
                return self.visit(node.body if flag else node.orelse)
            return self.generic_visit(node)

    def specialize(x):
        return ast.unparse(Specialize().visit(ast.parse(x)))

    source = "def analytic(y,t,p,u):" + setup + "    return (" + ",".join(rows) + ")\n"
    fixed = specialize(source)
    mask = dependencies(fixed)
    active = evolving(fixed)
    frozen = tuple(int(x) for x in np.flatnonzero(mask[list(active)].any(0)) if x not in active)
    if phase == "horizon":
        # Project onto ell <= 6. Dropped neighbours in the final retained
        # row are set to zero by the same state lift used below. Preserve
        # the genuine frozen metric inputs of the pre-fluid equations.
        if active != tuple(range(100)) or frozen != (100, 101):
            raise ValueError("Expected the pre-fluid radiation hierarchy")
        active = HORIZON_ROWS
    pattern = mask[np.ix_(active, active)]
    offset = 9 if compact else 3
    values = {q: f"y[{j}]" for j, q in enumerate(active)}
    values.update({q: f"p[{offset + j}]" for j, q in enumerate(frozen)})
    insert = "    y = (" + ",".join(values.get(j, "0.0") for j in range(N)) + ")\n"
    if compact:
        from .compact import reconstruction

        insert += reconstruction(split_quotients)
    fn = f"interval_{phase}_{int(compact)}" + ("_split" if split_quotients else "")
    body = (
        f"def {fn}(y,t,p,u):\n"
        + insert
        + setup
        + "    return ("
        + ",".join(rows[i] for i in active)
        + ")\n"
    )
    rhs = compile_callback(fn, specialize(body), math=math)
    # Only the unmodified interval function has the exact identity state map.
    rhs._abcmb_interval = active
    return Layout(active, frozen, pattern, rhs)
