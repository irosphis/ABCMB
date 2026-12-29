"""Apply the moving-output chain rule once after joining all physical intervals."""

import ast
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from .events import READ, SELECT
from .hierarchy import KEEP, N, compile_callback, expressions


class _ArrayGates(ast.NodeTransformer):
    """Use the aligned regime of each output, with no new physical formula."""

    def visit_IfExp(self, node):
        if ast.unparse(node.test) == "region < 0":
            # The pointwise switch rule is never used for aligned integration.
            return self.visit(node.orelse)
        node = self.generic_visit(node)
        return ast.Call(ast.Name("choose", ast.Load()), [node.test, node.body, node.orelse], [])

    def visit_BoolOp(self, node):
        if ast.unparse(node) != "ufa or rsa":
            raise ValueError("Unexpected hierarchy gate")
        return ast.BinOp(node.values[0], ast.BitOr(), node.values[1])


@lru_cache(None)
def field():
    """Only the derivatives of KEEP are needed, and only at the primal states."""
    preamble, rows = expressions()
    outputs = ", ".join(rows[i] for i in KEEP)
    source = f"def aligned_flow(y, p, u):{preamble}    return ({outputs},)\n"
    code = ast.unparse(_ArrayGates().visit(ast.parse(source)))
    return compile_callback("aligned_flow", code, choose=jnp.where)


def start(shape, dtype):
    """The six extra slope inputs require no direction columns."""
    cols, batch, modes, saves = shape
    if cols < 2:
        raise ValueError("The value-only solver has no moving-output derivative")
    return (
        jnp.zeros((batch, modes, saves, len(READ)), dtype),
        jnp.zeros((cols - 1, batch, modes, saves, len(KEEP)), dtype),
    )


def add(carry, history, active):
    """Select the untouched fixed-time sensitivities before moving any sample."""
    primal, tangent = carry
    if history.shape != (len(tangent) + 1, *primal.shape) or active.shape != primal.shape[:-1]:
        raise ValueError("Inconsistent active grid and saved state")
    keep = history[1:, ..., np.asarray(SELECT)]
    return (
        jnp.where(active[..., None], history[0], primal),
        jnp.where(active[None, ..., None], keep, tangent),
    )


def regions(edges, saved):
    """An interior boundary belongs to the right regime. Zero belongs to the last live one."""
    if len(edges) != 5:
        raise ValueError("Expected the four aligned ABCMB intervals")
    return sum(
        ((boundary[0, ..., None] < 0) & (saved >= boundary[0, ..., None])).astype(jnp.int32)
        for boundary in edges[1:-1]
    )


def finish(carry, k, u, times, phase):
    """Compute dY(t_i)/dp at all moving samples using one selected flow per point."""
    primal, tangent = carry
    if (
        phase.shape != primal.shape[:-1]
        or times.shape != (len(tangent) + 1, len(primal), primal.shape[2])
        or k.shape != (primal.shape[1],)
        or u.shape[:2] != times.shape[1:]
    ):
        raise ValueError("Incompatible observation clocks or coefficients")
    lookup = dict(zip(READ, jnp.moveaxis(primal, -1, 0), strict=True))
    state = tuple(lookup.get(i, 0.0) for i in range(N))
    flow = field()(state, (k[None, :, None], phase), tuple(jnp.moveaxis(u[:, None], -1, 0)))
    slope = jnp.stack([jnp.broadcast_to(r, phase.shape) for r in flow], -1)
    values = primal[..., np.asarray(SELECT)]
    corrected = tangent + slope[None] * times[1:, :, None, :, None]
    return jnp.concatenate((values[None], corrected), 0)
