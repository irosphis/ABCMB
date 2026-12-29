"""Single stage body for the buffered Rodas5P path with tangent equations."""

import numpy as np


def build(
    n,
    size,
    lu_dtype,
    write,
    stage_solve,
    stage_time,
    a_rows,
    c_rows,
    d_row,
    shared=None,
    stage_fields=False,
):
    """Read the original triangular arrays. Each stage solves one system per column.

    k_stages[s] is the increment, not its derivative with respect to time.
    The last two updates are incremental corrections to the current state.
    """
    from modax import _precision
    from modax._target import cuda

    if (
        size <= n
        or tuple(map(len, a_rows)) != (1, 2, 3, 4, 5)
        or tuple(map(len, c_rows)) != tuple(range(8))
        or len(stage_time) != 8
        or len(d_row) != 8
        or any(d_row[5:])
    ):
        raise ValueError("Unexpected buffered Rodas5P tableau")
    a = np.zeros((8, 8), dtype=_precision.REAL_NP)
    c = np.zeros_like(a)
    for s, row in enumerate(a_rows, 1):
        a[s, :s] = row
    for s, row in enumerate(c_rows):
        c[s, :s] = row
    d = np.asarray(d_row, dtype=_precision.REAL_NP)

    if shared is not None:
        from .coupling import CHANNELS, bind

        prepare, stage_solve = bind(*shared, lu_dtype)
        width = CHANNELS
    else:
        width = 1

        @cuda.jit(device=True)
        def prepare(du, y, t, p, pbuf, hseed, zero):
            pass

    reuse = shared is not None
    split = reuse and stage_fields and not hasattr(shared[0].system.rhs, "_abcmb_repeat")
    if split:
        from .stage_fields import WIDTH, bind as bind_fields, validate

        validate(stage_time)
        write_stage = bind_fields(shared[0], shared[1])
        field_width = WIDTH
    else:
        field_width = 1
        write_stage = write

    @cuda.jit(device=True)
    def one(
        u, lu, ipiv, rhs_buf, k_stages, work, dT, y, p_local, t, dt_use, inv_dt, pbuf, hseed, zero
    ):
        A = cuda.const.array_like(a)
        C = cuda.const.array_like(c)
        D = cuda.const.array_like(d)
        T = cuda.const.array_like(stage_time)
        if reuse:
            du = cuda.local.array(width, _precision.REAL_T)
            if split:
                data = cuda.local.array(field_width, _precision.REAL_T)
                delta = cuda.local.array(field_width, _precision.REAL_T)
            else:
                prepare(du, y, t, p_local, pbuf, hseed, zero)
        for s in range(8):
            if s == 0:
                for j in range(size):
                    u[j] = y[j]
            elif s < 6:
                for j in range(size):
                    v = A[s, 0] * k_stages[0, j]
                    for r in range(1, s):
                        v += A[s, r] * k_stages[r, j]
                    u[j] = y[j] + v
            else:
                for j in range(size):
                    u[j] += k_stages[s - 1, j]
            ts = t + T[s] * dt_use
            if split:
                write_stage(s, u, ts, p_local, work, pbuf, hseed, zero, data, delta, du)
            else:
                write(u, ts, p_local, work, pbuf, hseed, zero)
            for j in range(size):
                w = work[j]
                if D[s] != 0.0:
                    w = w + dt_use * D[s] * dT[j]
                if s > 0:
                    v = C[s, 0] * k_stages[0, j]
                    for r in range(1, s):
                        v += C[s, r] * k_stages[r, j]
                    w = w + v * inv_dt
                work[j] = w
            for j in range(n):
                rhs_buf[j] = lu_dtype(work[j])
            if reuse:
                stage_solve(lu, ipiv, rhs_buf, k_stages, s, work, y, p_local, t, pbuf, hseed, du)
            else:
                stage_solve(lu, ipiv, rhs_buf, k_stages, s, work, y, p_local, t, pbuf, hseed, zero)

    return one
