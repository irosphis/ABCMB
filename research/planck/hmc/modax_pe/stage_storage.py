"""Solve the two blocks of each unrolled Rodas5P stage in its final storage.

For a linear hierarchy the change in the shifted matrix at the beginning
of the trial is common to all eight stages. The unused right-hand side
buffer can carry the response coefficients between the stage calls.
"""


def eligible(plan, method, dtype):
    from modax import _precision
    from . import coupling

    return (
        not method.stage_loop
        and not method.fuse_stages
        and dtype == _precision.REAL_NP
        and plan.pattern is not None
        and plan.n >= coupling.CHANNELS
        and coupling.eligible(plan)
    )


def build(plan, seed, solve_local, dtype):
    from modax._target import cuda
    from .coupling import response

    prepare, apply, store = response(plan, seed)
    n = plan.n

    @cuda.jit(device=True)
    def solve(lu, ipiv, du, increments, s, work, y, p, t, pbuf, hseed, zero):
        # This runs on stage zero of every attempt, including a retry.
        if s == 0:
            prepare(du, y, t, p, pbuf, hseed, zero)
        row = increments[s]
        # The original sparse solver addresses only physical slots [0,n).
        solve_local(lu, ipiv, row)
        # The original rate in work[:n] has already entered the first RHS.
        store(apply(row, p, du), work, 0)
        for j in range(n):
            row[n + j] = dtype(work[n + j] + work[j])
        solve_local(lu, ipiv, row[n:])

    return solve


# Only redirect single-column early stages. The public solver and all
# other systems use the pinned implementation in the private copy.
PATCH = (
    (
        "    BUFFERED = not IN_PLACE\n",
        """    BUFFERED = not IN_PLACE
    from modax_pe.stage_storage import eligible as use_slots, build as slot_solver
    SLOTS = use_slots(plan, meth, lu_dtype)
    if SLOTS:
        stage_solve = slot_solver(plan, seed, solve_local, lu_dtype)
""",
    ),
    (
        """            if BUFFERED:
                for j in range(n):
                    rhs_buf[j] = lu_dtype(row(work[j], j, k_stages, dT, dt_use, inv_dt))
""",
        """            if BUFFERED:
                if SLOTS:
                    for j in range(n):
                        k_stages[s, j] = lu_dtype(row(work[j], j, k_stages, dT, dt_use, inv_dt))
                else:
                    for j in range(n):
                        rhs_buf[j] = lu_dtype(row(work[j], j, k_stages, dT, dt_use, inv_dt))
""",
    ),
)


GATE = "SLOTS = use_slots(plan, meth, lu_dtype)"
TAGGED = GATE + ' and getattr(plan.system.hook, "_abcmb_storage", False)'


def transform(code, *, undo=False, probe=False):
    for original, replacement in PATCH:
        if probe:
            replacement = replacement.replace(GATE, TAGGED)
        old, new = (replacement, original) if undo else (original, replacement)
        if code.count(old) != 1:
            raise ValueError("Unexpected modax stage layout")
        code = code.replace(old, new)
    return code
