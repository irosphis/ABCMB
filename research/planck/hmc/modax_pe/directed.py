"""Order ABCMB's nonsymmetric sparse factors before calling the original modax LU solver."""

from dataclasses import replace
from functools import cache


def order(pattern):
    """Minimize new directed entries at each simultaneous row/column elimination.

    Vertices in a row are encoded as bits. The graph is tiny and static
    for the lifetime of each specialized phase. Adding the diagonal
    accounts for the Rosenbrock shift, even when A has no self-coupling.
    """
    n = len(pattern)
    if not n or any(not 0 <= int(j) < n for row in pattern for j in row):
        raise ValueError("Expected a nonempty square sparsity pattern")
    rows = [1 << i for i in range(n)]
    for i, row in enumerate(pattern):
        for j in row:
            rows[i] |= 1 << int(j)
    active = (1 << n) - 1
    result = []
    while active:
        indices = [i for i in range(n) if active & (1 << i)]

        def score(i, active=active, indices=indices):
            target = rows[i] & active & ~(1 << i)
            incoming = [j for j in indices if j != i and rows[j] & (1 << i)]
            fill = sum((target & ~rows[j]).bit_count() for j in incoming)
            lower, upper = len(incoming), target.bit_count()
            return fill, lower * upper, lower + upper, i

        k = min(indices, key=score)
        for i in indices:
            if rows[i] & (1 << k):
                rows[i] |= rows[k]
        active ^= 1 << k
        result.append(k)
    return tuple(result)


def layout(pattern):
    """Let modax do symbolic factorization in the chosen order and restore physical indices."""
    from modax._sparse_direct import analyse

    permutation = order(pattern)
    inverse = {row: i for i, row in enumerate(permutation)}
    relabelled = tuple(tuple(sorted(inverse[col] for col in pattern[row])) for row in permutation)
    return replace(analyse(relabelled, "natural"), order=permutation)


@cache
def solver(pattern):
    """Retain the modax 0.9.0 compressed Jacobian, factorization and solve code generators."""
    from modax._sparse_direct import (
        SparseDirectSolver,
        _make_factorize,
        _make_solve,
        compressed_jacobian,
    )

    chosen = layout(pattern)
    return SparseDirectSolver(
        chosen,
        compressed_jacobian(pattern, chosen),
        _make_factorize(chosen, "never"),
        _make_solve(chosen, "never"),
    )
