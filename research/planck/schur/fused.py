"""Experimental single-program backsolve for compact multipole Schur factors."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt


def fused_apply(factors, rhs, tails, core, *, interpret=False):
    """One Triton program for the core and all disjoint tails of a single RHS."""
    top, inv, coupling = factors
    h, n = top.shape
    nb, width = coupling.shape
    # Static index metadata is shared by the batch. Use explicit operands
    # so the pallas kernel captures no non-scalar constants.
    start, end = np.asarray(tails, dtype=np.int32).T
    ports = np.searchsorted(core, start - 1).astype(np.int32)
    layout = jnp.asarray(np.stack([start, end, ports]), dtype=jnp.int32)
    core = jnp.asarray(core, dtype=jnp.int32)

    def kernel(P, T, W, r, ids, spec, dst):
        i = jnp.arange(pl.next_power_of_2(h), dtype=jnp.int32)
        j = jnp.arange(pl.next_power_of_2(n), dtype=jnp.int32)
        a = jnp.arange(pl.next_power_of_2(nb), dtype=jnp.int32)
        k = jnp.arange(pl.next_power_of_2(width), dtype=jnp.int32)
        # Core solution, with the eliminated tail contributions already in P.
        R = plt.load(r.at[j,], mask=j < n, other=0.0)
        mat = plt.load(
            P.at[i[:, None], j[None, :]], mask=(i[:, None] < h) & (j[None, :] < n), other=0.0
        )
        x = jnp.sum(mat * R[None, :], axis=1)
        where = plt.load(ids.at[i,], mask=i < h, other=n)
        plt.store(dst.at[where,], x, mask=i < h)
        lo = plt.load(spec.at[0, a], mask=a < nb, other=0)
        hi = plt.load(spec.at[1, a], mask=a < nb, other=0)
        port = plt.load(spec.at[2, a], mask=a < nb, other=0)
        q = lo[:, None] + k[None, :]
        valid = q < hi[:, None]
        b = plt.load(r.at[q,], mask=valid, other=0.0)
        ti = plt.load(
            T.at[a[:, None, None], k[None, :, None], k[None, None, :]],
            mask=valid[:, :, None] & valid[:, None, :],
            other=0.0,
        )
        w = plt.load(W.at[a[:, None], k[None, :]], mask=valid, other=0.0)
        anchor = jnp.sum(jnp.where(port[:, None] == i[None, :], x[None, :], 0.0), axis=1)
        y = jnp.sum(ti * b[:, None, :], axis=2) - w * anchor[:, None]
        plt.store(dst.at[jnp.where(valid, q, n),], y, mask=valid)

    apply = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n,), rhs.dtype),
        grid=(1,),
        interpret=interpret,
        backend="triton",
        compiler_params=plt.CompilerParams(num_warps=4),
        name="hierarchy_schur_apply",
    )

    @jax.custom_jvp
    def solve(P, T, W, b):
        return apply(P, T, W, b, core, layout)

    @solve.defjvp
    def solve_jvp(primals, tangents):
        # The masked Pallas loads in JAX 0.8.1 have an incomplete JVP rule.
        # Differentiate the equivalent array expression, including all factors.
        from abcmb.utils.fixediter_kvaerno5 import hierarchy_layout

        _, block, _, ports, pos = hierarchy_layout(n, tails)

        def reference(P, T, W, b):
            x = P @ b
            local = jnp.sum(T * b[block][:, None, :], axis=-1)
            y = local - W * x[ports, None]
            return jnp.concatenate((x, y.ravel()))[pos]

        return solve(*primals), jax.jvp(reference, primals, tangents)[1]

    return solve(top, inv, coupling, rhs)
