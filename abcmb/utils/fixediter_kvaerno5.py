from typing import ClassVar

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def jacobian_structure(pattern, block=8):
    """
    Given a measured Jacobian pattern, find structure for structured_inverse.

    Identifies hubs (variables with a nonzero off the tridiagonal in their row
    or column), runs of tridiagonal blocks, and separator variables between
    runs of size `block` that will be treated as hubs to ensure no nonzero 
    components off the diagonal (but within the tridiagonal) are lost.

    Parameters:
    -----------
    pattern : array
        Boolean (n, n) sparsity pattern of the Jacobian
    block : int, optional
        Largest block size.  Defaults to 8.

    Returns:
    --------
    (hubs, blocks) : (tuple, tuple)
        Hub indices, and each block's indices padded with n to length
        `block` (nested tuples, so hashable)
    """
    nz = np.asarray(pattern, dtype=bool)
    n = len(nz)
    off = nz & ~np.eye(n, dtype=bool)
    far = off & (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) != 1)
    hub = set(np.nonzero(far.any(0) | far.any(1))[0].tolist())
    blocks, cur = [], []
    for i in range(n):
        if i in hub or len(cur) == block:
            hub.add(i)
            if cur:
                blocks.append(cur)
            cur = []
        else:
            cur.append(i)
    if cur:
        blocks.append(cur)
    return tuple(sorted(hub)), tuple(tuple(v) + (n,) * (block - len(v)) for v in blocks)


def dropped_mask(structure, n):
    """
    Entries of an (n, n) matrix that structured_inverse ignores: those
    coupling two different blocks, tracked for checks of the structured
    inverse.

    Parameters:
    -----------
    structure : tuple
        Output of jacobian_structure
    n : int
        Matrix size

    Returns:
    --------
    np.ndarray
        Boolean (n, n) mask
    """
    which = np.full(n + 1, -1)
    for b, v in enumerate(structure[1]):
        which[list(v)] = b
    w = which[:n]
    return (w[:, None] >= 0) & (w[None, :] >= 0) & (w[:, None] != w[None, :])


def check_structure(x, violation):
    """
    Return x, or raise if a solve met a coupling its structure drops.

    Parameters:
    -----------
    x : array
        Any output of the solve
    violation : array
        The FixedIterKvaerno5 solver state at the end of the solve

    Returns:
    --------
    array
        x
    """
    return eqx.error_if(x, violation > 1e-10,
                        "fixediter_kvaerno5: the Jacobian couples variables that its structure treats as "
                        "independent. Use PE_solver='kvaerno5'.")


def structured_inverse(M, structure):
    """
    Inverse of a matrix `M` with the sparsity of `structure`, according to
    
    M^-1 = [[S^-1, -S^-1 U T^-1], [-T^-1 V S^-1, T^-1 + T^-1 V S^-1 U T^-1]],
    S = H - U T^-1 V.

    where H, U, T, and V are identifiable from `structure`.

    Parameters:
    -----------
    M : array
        (n, n) matrix
    structure : tuple
        Output of jacobian_structure

    Returns:
    --------
    array
        (n, n) inverse of M with its dropped_mask entries set to zero
    """
    hub, blk = (np.asarray(s, dtype=int) for s in structure)
    n = M.shape[0]
    if blk.size == 0:
        return jnp.linalg.inv(M)
    nb, b = blk.shape
    h = len(hub)
    pad = blk == n
    order = np.concatenate([hub, blk.reshape(-1)])
    pos = np.zeros(n, dtype=int)
    pos[order[order < n]] = np.nonzero(order < n)[0]
    Mx = jnp.zeros((n + 1, n + 1), M.dtype).at[:n, :n].set(M)
    T = jnp.where(pad[:, :, None] | pad[:, None, :], jnp.eye(b, dtype=M.dtype), Mx[blk[:, :, None], blk[:, None, :]])
    Ti = jnp.linalg.inv(T)                                            # (nb, b, b)
    U = Mx[hub[:, None, None], blk[None]]                             # (h, nb, b)
    V = Mx[blk[:, :, None], hub[None, None, :]]                       # (nb, b, h)
    W = jnp.einsum("nij,njg->nig", Ti, V).reshape(nb * b, h)          # T^-1 V
    Z = jnp.einsum("hni,nij->hnj", U, Ti).reshape(h, nb * b)          # U T^-1
    A = jnp.linalg.inv(M[hub[:, None], hub[None, :]] - U.reshape(h, nb * b) @ W)
    AZ = A @ Z
    D = (W @ AZ).reshape(nb, b, nb, b).at[np.arange(nb), :, np.arange(nb), :].add(Ti).reshape(nb * b, nb * b)
    return jnp.block([[A, -AZ], [-W @ A, D]])[pos[:, None], pos[None, :]]


def multipole_tails(species_list):
    """Return half-open ranges of ell >= 3 for supported scalar species."""
    from .. import species

    tails = []
    for fluid in species_list:
        kind = type(fluid)
        if kind in (species.DarkEnergy, species.ColdDarkMatter, species.Baryon):
            continue
        if kind is species.Photon:
            lengths = [fluid.num_F_ell_modes, fluid.num_G_ell_modes]
        elif kind is species.MasslessNeutrino:
            lengths = [fluid.num_equations]
        elif kind is species.MassiveNeutrino:
            lengths = [fluid.num_ells_per_bin] * 3
        else:
            return ()
        start = int(fluid.first_idx)
        for length in lengths:
            end = start + int(length)
            if length < 6:
                return ()
            tails.append((start + 3, end))
            start = end
    return tuple(tails)


def coloring(n, tails):
    """Separate low moments and reuse three directions across tridiagonal tails."""
    mask = np.ones((n, n), dtype=bool)
    colors = np.full(n, -1, dtype=int)
    rows = np.arange(n)[:, None]
    for start, end in tails:
        columns = np.arange(start, end)
        # The first tail column also drives this hierarchy's quadrupole.
        mask[:, start:end] = (np.abs(rows - columns) <= 1) & (rows < end)
        colors[start:end] = np.arange(end - start) % 3
    core = np.flatnonzero(colors < 0)
    colors[colors >= 0] += len(core)
    colors[core] = np.arange(len(core))
    return colors, mask


def compressed_jacobian(fun, y, tails):
    """Recover the full stage Jacobian from grouped directional derivatives."""
    colors, mask = coloring(y.size, tails)
    seeds = np.eye(colors.max() + 1)[colors].T

    def push(direction):
        return jax.jvp(fun, (y,), (direction,))[1]

    # With JAX 0.8.1, folding constant seeds through nested vmaps can
    # corrupt the off-diagonal entries of the photon temperature hierarchy.
    directions = jax.lax.optimization_barrier(jnp.asarray(seeds, dtype=y.dtype))
    columns = jax.vmap(push, out_axes=1)(directions)
    return jnp.where(mask, columns[:, colors], 0.0)


def hierarchy_layout(n, tails):
    """Core, padded tails, interface indices and permutation back to species order.

    Each high-multipole tail [a, b) communicates only through the pair (a-1, a).
    Padding duplicates a valid index for safe gathers and is projected out.
    """
    if not tails or any(not 0 < a < b <= n for a, b in tails):
        raise ValueError("Invalid multipole tails.")
    if any(end >= start for (_, end), (start, _) in zip(tails, tails[1:])):
        raise ValueError("Tails must be ordered and separated by core variables.")
    starts, stops = np.asarray(tails).T
    indices = starts[:, None] + np.arange(max(stops - starts))
    valid = indices < stops[:, None]
    core = np.delete(np.arange(n), indices[valid])
    ports = np.searchsorted(core, starts - 1)
    pos = np.empty(n, dtype=int)
    pos[core] = np.arange(core.size)
    pos[indices[valid]] = core.size + np.flatnonzero(valid)
    return core, np.where(valid, indices, 0), valid, ports, pos


def hierarchy_dropped(n, tails):
    """Entries ignored by the rank-one Schur complement, checked at each factorization."""
    core, _, _, _, _ = hierarchy_layout(n, tails)
    dropped = np.ones((n, n), dtype=bool)
    dropped[np.ix_(core, core)] = False
    for a, b in tails:
        dropped[a:b, a:b] = False
        dropped[a, a-1] = dropped[a-1, a] = False
    return dropped


def cyclic_inverse(T):
    """Invert padded tridiagonal tails by parallel cyclic reduction.

    Each round eliminates the two neighbours at distance stride from
    every row. Solve against all unit vectors in parallel. The caller
    checks tridiagonality. Reject unsafe pivots instead of silently
    propagating nonfinite entries. Used for tangents and shared linear stages.
    """
    n = T.shape[-1]
    diag = jnp.diagonal(T, axis1=-2, axis2=-1)
    lower = jnp.pad(jnp.diagonal(T, -1, -2, -1), ((0, 0), (1, 0)))
    upper = jnp.pad(jnp.diagonal(T, 1, -2, -1), ((0, 0), (0, 1)))
    rhs = jnp.broadcast_to(jnp.eye(n, dtype=T.dtype), T.shape)
    invalid = jnp.zeros_like(diag, dtype=bool)
    stride = 1
    while stride < n:
        # Zero boundary coefficients remove the wraparound from roll.
        invalid |= (diag <= 0) | ~jnp.isfinite(diag)
        diag = jnp.where(invalid, 1., diag)
        left = -lower / jnp.roll(diag, stride, axis=1)
        right = -upper / jnp.roll(diag, -stride, axis=1)
        diag = diag + left * jnp.roll(upper, stride, axis=1) + right * jnp.roll(lower, -stride, axis=1)
        lower = left * jnp.roll(lower, stride, axis=1)
        upper = right * jnp.roll(upper, -stride, axis=1)
        rhs = (rhs + left[..., None] * jnp.roll(rhs, stride, axis=1)
               + right[..., None] * jnp.roll(rhs, -stride, axis=1))
        stride *= 2
    invalid |= (diag <= 0) | ~jnp.isfinite(diag)
    result = rhs / jnp.where(invalid, 1., diag)[..., None]
    return eqx.error_if(result, jnp.any(invalid) | ~jnp.all(jnp.isfinite(result)),
                        "Invalid cyclic reduction pivot or inverse")


def hierarchy_factor(M, tails, *, cyclic=False, precision="fp64"):
    """Factor a dimensionless stage matrix in the requested arithmetic.

    Mixed mode keeps the Schur complement in double precision. The tail
    blocks are uncoupled tridiagonal systems without stiff baryon drag.
    The physical RHS and error controller always use the state dtype.
    """
    if precision not in ("fp64", "mixed", "fp32"):
        raise ValueError("Expected linear_precision='fp64', 'mixed' or 'fp32'")
    if precision == "fp32":
        M = M.astype(jnp.float32)
    core, block, valid, ports, pos = hierarchy_layout(M.shape[0], tails)
    first = block[:, 0]
    boundary = core[ports]
    T = M[block[:, :, None], block[:, None, :]]
    T = jnp.where(valid[:, :, None] & valid[:, None, :], T, jnp.eye(block.shape[1], dtype=M.dtype))
    if precision == "mixed":
        T = T.astype(jnp.float32)
    Ti = cyclic_inverse(T) if cyclic else jnp.linalg.inv(T)
    # U and V each have one nonzero per tail, at its first multipole.
    u, v = M[boundary, first], M[first, boundary]
    W = Ti[:, :, 0] * v[:, None].astype(Ti.dtype)
    Z = (Ti[:, 0, :] * u[:, None].astype(Ti.dtype)).astype(M.dtype)
    S = M[core[:, None], core[None, :]].at[ports, ports].add(-u * W[:, 0].astype(M.dtype))
    A = jnp.linalg.inv(S)
    AZ = (A[:, ports, None] * Z[None, :, :]).reshape(core.size, -1)
    top = jnp.concatenate((A, -AZ), axis=1)[:, pos]
    return top, Ti, W


def hierarchy_apply(factors, rhs, tails):
    """Apply a precomputed chord solve without forming the full inverse."""
    top, Ti, W = factors
    _, block, _, ports, pos = hierarchy_layout(rhs.size, tails)
    # Do not silently substitute TF32 for FP32 on recent accelerators.
    x = jnp.matmul(top, rhs.astype(top.dtype), precision=jax.lax.Precision.HIGHEST)
    # Dummy entries solve an isolated identity system and are never returned.
    local = jnp.sum(Ti * rhs[block][:, None, :].astype(Ti.dtype), axis=-1)
    y = local - W * x[ports, None].astype(W.dtype)
    return jnp.concatenate((x, y.reshape(-1).astype(x.dtype)))[pos].astype(rhs.dtype)


def banded_factor(fun, y, scale, tails, packed, *, checked_cyclic=False):
    """Assemble only the Schur core, ports and three diagonals of each tail.

    The checked cyclic path also returns a scaled consistency defect.
    It is used for the linear scalar hierarchy after structural probing.
    """
    n = y.size
    core, block, valid, ports, _ = hierarchy_layout(n, tails)
    colors, allowed = coloring(n, tails)
    seeds = np.eye(colors.max() + 1)[colors].T
    if checked_cyclic:
        if not packed:
            raise ValueError("Cyclic factors require the packed representation")
        # A separate probe catches incompatible couplings without restoring
        # the full matrix. It is a diagnostic, not a proof of sparsity.
        witness = np.cos(1. + np.arange(n) * np.sqrt(2.))
        allowed &= ~hierarchy_dropped(n, tails)
        weights = (allowed * witness[None]) @ seeds.T
        seeds = np.concatenate((seeds, witness[None]))
    directions = jax.lax.optimization_barrier(jnp.asarray(seeds, y.dtype))

    def push(direction):
        return jax.jvp(fun, (y,), (direction,))[1]

    cols = -scale * jax.vmap(push, out_axes=1)(directions)
    if checked_cyclic:
        cols, observed = cols[:, :-1], cols[:, -1]
        terms = cols * jnp.asarray(weights, dtype=cols.dtype)
        residual = jnp.abs(observed - terms.sum(axis=1))
        defect = jnp.max(residual / (1. + jnp.abs(terms).sum(axis=1)))
        defect = jnp.where(jnp.isfinite(defect), defect, jnp.inf)
    first = block[:, 0]
    u = cols[core[ports], colors[first]]
    v = cols[first, ports]
    # Ignore padding and project it onto decoupled identity equations.
    center = 1 + jnp.where(valid, cols[block, colors[block]], 0.)
    lower = jnp.where(valid[:, 1:], cols[block[:, 1:], colors[block[:, :-1]]], 0.)
    upper = jnp.where(valid[:, 1:], cols[block[:, :-1], colors[block[:, 1:]]], 0.)
    diags = jnp.pad(lower, ((0, 0), (1, 0))), center, jnp.pad(upper, ((0, 0), (0, 1)))
    if packed:
        # A single batched call on short padded blocks. Only assemble
        # these small blocks, never the full state Jacobian or inverse.
        k = np.arange(center.shape[-1])
        tri = jnp.where(k[:, None] == k[None, :], center[:, :, None], 0.)
        tri += jnp.where(k[:, None] == k[None, :] + 1, diags[0][:, :, None], 0.)
        tri += jnp.where(k[:, None] + 1 == k[None, :], diags[2][:, :, None], 0.)
        Ti = cyclic_inverse(tri) if checked_cyclic else jnp.linalg.inv(tri)
        W = Ti[:, :, 0] * v[:, None]
        S = jnp.eye(core.size, dtype=y.dtype) + cols[core, :core.size]
        S = S.at[ports, ports].add(-u * W[:, 0])
        A = jnp.linalg.inv(S)
        Z = Ti[:, 0, :] * u[:, None]
        AZ = (A[:, ports, None] * Z[None, :, :]).reshape(core.size, -1)
        pos = hierarchy_layout(n, tails)[-1]
        factors = jnp.concatenate((A, -AZ), axis=1)[:, pos], Ti, W
        return (factors, defect) if checked_cyclic else factors
    V = jnp.zeros_like(center).at[:, 0].set(v)
    W = jax.lax.linalg.tridiagonal_solve(*diags, V[..., None])[..., 0]
    S = jnp.eye(core.size, dtype=y.dtype) + cols[core, :core.size]
    S = S.at[ports, ports].add(-u * W[:, 0])
    return jax.scipy.linalg.lu_factor(S), diags, W, u


def banded_apply(factors, rhs, tails):
    """Apply the Schur solve using the tridiagonal tail systems and core LU."""
    lu, diags, W, u = factors
    core, block, _, ports, pos = hierarchy_layout(rhs.size, tails)
    local = jax.lax.linalg.tridiagonal_solve(*diags, rhs[block, None])[..., 0]
    b = rhs[core].at[ports].add(-u * local[:, 0])
    x = jax.scipy.linalg.lu_solve(lu, b)
    result = local - W * x[ports, None]
    return jnp.concatenate((x, result.reshape(-1)))[pos]


@eqx.filter_custom_jvp
def _implicit_slopes(vf, times, dt, y0, args, slopes, first, *, tails, mode, precision):
    """Keep the chord solution, but differentiate the implicit stage equations."""
    return slopes


@_implicit_slopes.def_jvp
def _implicit_slopes_jvp(primals, tangents, *, tails, mode, precision):
    vf, times, dt, y0, args, slopes, first = primals
    tab = diffrax.Kvaerno5.tableau
    gamma = tab.a_diagonal[1]
    # Hold all slopes fixed for this partial derivative. Include the start
    # state, stage times, step length, background, and all model parameters.
    weights = np.diag(tab.a_diagonal.copy())
    for i, row in enumerate(tab.a_lower, start=1):
        weights[i, :i] = row
    increments = jnp.asarray(weights) @ jnp.stack(slopes)

    def forcing(field, ts, h, initial, params):
        states = initial + h * increments
        return jax.vmap(field, in_axes=(0, 0, None))(ts, states, params)

    _, source = eqx.filter_jvp(forcing, primals[:5], tangents[:5])

    if source is None:  # Equinox symbolic zero for an unused parameter.
        return slopes, tuple(jnp.zeros_like(f) for f in slopes)

    # For the supported linear scalar hierarchy F(t,y)=A(t)y. The first
    # factor is already available. Nodes 5 and 6 coincide, so just four
    # more factorizations are needed, independent of the direction count.
    if mode in ("joint", "shared", "colored"):
        first, extra = first
    elif mode in ("banded", "packed"):
        def factor(t):
            return banded_factor(
                lambda y: vf(t, y, args), jnp.zeros_like(y0), gamma * dt, tails, mode == "packed"
            )

        extra = jax.vmap(factor)(times[2:6])
    else:
        def factor(t):
            A = jax.jacfwd(lambda y: vf(t, y, args))(jnp.zeros_like(y0))
            return jnp.eye(y0.size, dtype=y0.dtype) - gamma * dt * A

        matrices = jax.vmap(factor)(times[2:6])
        dropped = hierarchy_dropped(y0.size, tails)
        if mode == "cyclic":
            dropped |= ~coloring(y0.size, tails)[1]
        idx = np.flatnonzero(dropped)
        if idx.size:
            violation = jnp.max(jnp.abs(matrices.reshape(4, -1)[:, idx]))
            matrices = check_structure(matrices, violation)
        extra = jax.vmap(lambda m: hierarchy_factor(
            m, tails, cyclic=mode == "cyclic", precision=precision
        ))(matrices)

    # (I - gamma*h*A_i) df_i = source_i + h*A_i*sum_{j<i} a_ij df_j.
    # Shift the unknown to avoid a separate dense A_i product.
    ds = [source[0]]
    for i, row in enumerate(tab.a_lower, start=1):
        factors = first if i == 1 else jax.tree.map(lambda a: a[min(i - 2, 3)], extra)
        shift = sum(a * d for a, d in zip(row, ds)) / gamma
        apply = banded_apply if i > 1 and mode == "banded" else hierarchy_apply
        ds.append(apply(factors, source[i] + shift, tails) - shift)
    return slopes, tuple(ds)


class FixedIterKvaerno5(diffrax.AbstractSolver):
    """
    Kvaerno5 with a fixed number of chord iterations per implicit stage
    and a structured inverse.  y must be a 1-D array.

    The solver state is the largest entry of the chord-iteration matrix
    dropped by the structure so far; pass it to check_structure after the 
    solve.

    Attributes:
    -----------
    structure : tuple
        Output of jacobian_structure for the Jacobian of the vector field
    n_iter : int
        Chord iterations per implicit stage.  Defaults to 6.
    conv_weight : float
        Weight of each stage's last update in the error estimate.  Defaults
        to 100.
    roll_chord : bool
        Keep the chord iterations in a loop to limit compiler memory usage.

    """
    structure: tuple = eqx.field(static=True)
    n_iter: int = eqx.field(static=True, default=6)
    conv_weight: float = eqx.field(static=True, default=100.0)
    roll_chord: bool = eqx.field(static=True, default=False)

    # Research options. Only enable on the standard linear scalar hierarchy.
    tails: tuple = eqx.field(static=True, default=())
    stages: str = eqx.field(static=True, default="chord")
    schur_tails: tuple = eqx.field(static=True, default=())
    implicit_jvp: bool | str = eqx.field(static=True, default=False)
    linear_precision: str = eqx.field(static=True, default="fp64")

    term_structure: ClassVar = diffrax.AbstractTerm
    interpolation_cls: ClassVar = diffrax.Kvaerno5.interpolation_cls

    def order(self, terms):
        return 5

    def error_order(self, terms):
        return 5

    def init(self, terms, t0, t1, y0, args):
        return jnp.zeros((), jnp.result_type(y0))

    def _jacobian(self, fun, state):
        if self.tails:
            return compressed_jacobian(fun, state, self.tails)
        return jax.jacfwd(fun)(state)

    def _linear_operators(self, vf, ts, y0, args, gdt, solver_state):
        # At fixed time, k, and background, F(t,y) = A(t)y. The six implicit
        # stages have only five distinct nodes. Their operators are independent
        # of all the preceding stage values, even across the RSA switch.
        def operator(t):
            return self._jacobian(lambda y: vf(t, y, args), jnp.zeros_like(y0))

        matrices = jax.vmap(operator)(jnp.stack(ts[1:-1]))
        idx = np.flatnonzero(dropped_mask(self.structure, y0.shape[0]))
        if idx.size:
            bad = jnp.abs(gdt) * jnp.max(jnp.abs(matrices.reshape(5, -1)[:, idx]))
            solver_state = jax.lax.stop_gradient(jnp.maximum(solver_state, bad))
        eye = jnp.eye(y0.size, dtype=y0.dtype)
        if self.stages == 'direct':
            # No stop_gradient here. Both dA and d(I - gamma*dt*A)^-1
            # contribute to the sensitivity of each stage.
            inverses = jax.vmap(lambda A: structured_inverse(eye - gdt*A, self.structure))(matrices)
        else:
            # Same frozen preconditioner and six chord iterations as the fork.
            first = jax.lax.stop_gradient(eye - gdt*matrices[0])
            inverses = structured_inverse(first, self.structure)[None]
        return matrices, inverses, solver_state

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        tab = diffrax.Kvaerno5.tableau
        dt = t1 - t0
        vf = eqx.filter_jit(terms.vf)          # traced once per step, not once per iteration
        gdt = tab.a_diagonal[1] * dt
        ts = [t0] + [t0 + c * dt for c in tab.c]
        if self.implicit_jvp:
            if not self.schur_tails or self.stages != 'chord' or self.tails:
                raise ValueError("implicit_jvp requires uncompressed Schur chord stages")
            # Differentiate the stage roots, not the iteration history.
            inputs = (vf, jnp.stack(ts), dt, y0, args)
            vf, ts, dt, y0, args = jax.tree.map(
                lambda x: jax.lax.stop_gradient(x) if eqx.is_inexact_array(x) else x, inputs
            )
            gdt = tab.a_diagonal[1] * dt
        f = [vf(ts[0], y0, args)]
        if self.stages != 'chord':
            matrices, inverses, solver_state = self._linear_operators(
                vf, ts, y0, args, gdt, solver_state)
            minv = inverses[0]
        else:
            minv = None
        if self.implicit_jvp == "colored":
            # Five distinct nodes, 25 individual core columns and three
            # tail colors in the standard hierarchy. The extra direction
            # checks the assumed sparsity for each node at runtime.
            if self.linear_precision != "fp64":
                raise ValueError("Colored shared stages require FP64")
            def grouped(t):
                return banded_factor(lambda y: vf(t, y, args), jnp.zeros_like(y0),
                                     gdt, self.schur_tails, True, checked_cyclic=True)

            factors, defects = jax.vmap(grouped)(ts[1:6])
            solver_state = jax.lax.stop_gradient(jnp.maximum(solver_state, jnp.max(defects)))
            minv = jax.tree.map(lambda a: a[0], factors)
            extra = jax.tree.map(lambda a: a[1:], factors)
        elif self.implicit_jvp in ("joint", "shared"):
            # The linear scalar hierarchy has a state-independent Jacobian.
            # Nodes 5 and 6 coincide. Batch all five distinct matrices before
            # the first chord iteration, then reuse them in the tangent rule.
            def matrix(t):
                J = self._jacobian(lambda y: vf(t, y, args), jnp.zeros_like(y0))
                return jnp.eye(y0.size, dtype=y0.dtype) - gdt * J

            matrices = jax.vmap(matrix)(ts[1:6])
            dropped = hierarchy_dropped(y0.size, self.schur_tails)
            if self.implicit_jvp == "shared":
                dropped |= ~coloring(y0.size, self.schur_tails)[1]
            idx = np.flatnonzero(dropped)
            if idx.size:
                defect = jnp.max(jnp.abs(matrices.reshape(5, -1)[:, idx]))
                solver_state = jax.lax.stop_gradient(jnp.maximum(solver_state, defect))
            factors = jax.vmap(lambda m: hierarchy_factor(
                m, self.schur_tails, cyclic=self.implicit_jvp == "shared", precision=self.linear_precision
            ))(matrices)
            minv = jax.tree.map(lambda a: a[0], factors)
            extra = jax.tree.map(lambda a: a[1:], factors)

        conv = 0.0
        for i in range(1, len(tab.c) + 1):
            ypart = y0 + dt * sum(a * fj for a, fj in zip(tab.a_lower[i - 1], f))
            if self.implicit_jvp in ("shared", "colored"):
                # For a linear scalar hierarchy the same stage factors solve
                # both (I - gdt A_i) f_i = F_i(ypart) and the tangent equations.
                # Correct the residual with the original physical RHS and
                # retain that correction in the controller's error estimate.
                block = minv if i == 1 else jax.tree.map(lambda a: a[min(i - 2, 3)], extra)
                fi = hierarchy_apply(block, vf(ts[i], ypart, args), self.schur_tails)
                residual = fi - vf(ts[i], ypart + gdt * fi, args)
                dfi = hierarchy_apply(block, residual, self.schur_tails)
                fi = fi - dfi
                conv = conv + jnp.abs(gdt * dfi)
                f.append(fi)
                continue
            fi = sum(p * fj for p, fj in zip(tab.a_predictor[i - 1], f))
            if minv is None:
                y_jac, a_jac = jax.lax.stop_gradient((ypart + gdt * fi, args))
                J = self._jacobian(lambda y: vf(ts[i], y, a_jac), y_jac)
                if self.schur_tails:
                    dropped = hierarchy_dropped(y0.size, self.schur_tails)
                    if self.implicit_jvp in ("banded", "packed"):
                        dropped |= ~coloring(y0.size, self.schur_tails)[1]
                    idx = np.flatnonzero(dropped)
                else:
                    idx = np.flatnonzero(dropped_mask(self.structure, y0.shape[0]))
                if idx.size:
                    dropped = jnp.abs(gdt) * jnp.max(jnp.abs(J.reshape(-1)[idx]))
                    solver_state = jax.lax.stop_gradient(jnp.maximum(solver_state, dropped))
                M = jnp.eye(y0.size, dtype=y0.dtype) - gdt * J
                if self.schur_tails:
                    minv = jax.lax.stop_gradient(hierarchy_factor(
                        M, self.schur_tails, precision=self.linear_precision
                    ))
                else:
                    minv = jax.lax.stop_gradient(structured_inverse(M, self.structure))

            if self.stages != 'chord':
                node = min(i-1, 4)
                A = matrices[node]
                if self.stages == 'direct':
                    # Solve the implicit equation at this stage's actual time.
                    # Correct its residual once using the physical RHS. Retain
                    # this correction in the controller's convergence estimate.
                    inv = inverses[node]
                    fi = inv @ (A @ ypart)
                    dfi = inv @ (fi - vf(ts[i], ypart + gdt*fi, args))
                    f.append(fi - dfi)
                    conv = conv + jnp.abs(gdt * dfi)
                    fi = f[-1]
                    continue

            def chord(_, carry):
                value, _ = carry
                y = ypart + gdt * value
                rhs = A @ y if self.stages == "matrix" else vf(ts[i], y, args)
                if self.schur_tails:
                    update = hierarchy_apply(minv, value - rhs, self.schur_tails)
                else:
                    update = minv @ (value - rhs)
                return value - update, update

            dfi = jnp.zeros_like(fi)
            if self.roll_chord:
                fi, dfi = jax.lax.fori_loop(0, self.n_iter, chord, (fi, dfi))
            else:
                for j in range(self.n_iter):
                    fi, dfi = chord(j, (fi, dfi))
            conv = conv + jnp.abs(gdt * dfi)
            f.append(fi)
        if self.implicit_jvp:
            factors = (minv, extra) if self.implicit_jvp in ("joint", "shared", "colored") else minv
            f = _implicit_slopes(*inputs, tuple(f), factors, tails=self.schur_tails,
                                 mode=self.implicit_jvp, precision=self.linear_precision)
            _, _, dt, y0, _ = inputs
            gdt = tab.a_diagonal[1] * dt
            ypart = y0 + dt * sum(a * fj for a, fj in zip(tab.a_lower[-1], f))
            fi = f[-1]
        y1 = ypart + gdt * fi
        y_error = jnp.abs(dt * sum(b * fj for b, fj in zip(tab.b_error, f))) + self.conv_weight * conv
        dense_info = dict(y0=y0, y1=y1, k=jnp.stack([dt * fj for fj in f]))
        return y1, y_error, dense_info, solver_state, diffrax.RESULTS.successful

    def func(self, terms, t0, y0, args):
        return terms.vf(t0, y0, args)
