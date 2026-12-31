"""A conditional Plik transition on the actual retained FP64 sky.

The split integrator computes each force afresh. Verlet needs the new
force before its next half kick. Its retained spectral columns give
that force without repeating the integration at the same cosmology.
"""

import jax
import jax.numpy as jnp
from foreground import FIXED, conditional, kernel, refresh_keys


CHECKS = (
    "Gaussian factor",
    "metric",
    "fixed proposal",
    "fixed coordinates",
    "decode",
    "low multipoles",
    "rescored force",
)


def checks(valid, root, z, candidate, x, y, roundtrip, parts, trial):
    """Distinguish a changed conditional state from roundoff in a second decode."""
    # At the point of scoring, both the physical rows and their whitened
    # coordinates must preserve all nine fixed entries exactly.  Reapplying
    # the transform elsewhere in a fused executable can round differently.
    same = jnp.all(z[:, :FIXED] == candidate[:, :FIXED], axis=1)
    same &= jnp.all(x[:, :FIXED] == y[:, :FIXED], axis=1)
    diff = jnp.abs(roundtrip[:, :FIXED] - x[:, :FIXED])
    relative = jnp.max(diff / (1 + jnp.abs(x[:, :FIXED])), axis=-1)
    decoded = jnp.max(jnp.abs(roundtrip - y), axis=-1)
    low = jnp.max(jnp.abs(trial[:, 1:3] - parts[:, 1:3]), axis=-1)
    failures = (
        ~valid,
        ~jnp.all(root[:FIXED, FIXED:] == 0),
        ~same,
        ~(relative <= 32 * jnp.finfo(x.dtype).eps),
        ~(decoded < 1e-10),
        ~(low < 1e-8),
    )
    code = sum(jnp.asarray(flag, jnp.int32) << i for i, flag in enumerate(failures))
    return code, jnp.stack((relative, decoded, low), axis=1)


def build(
    data,
    names,
    center,
    spec,
    score,
    count,
    seed,
    shift,
    encode,
    decode,
    *,
    refresh=None,
    multiple_try=False,
    record_means=False,
):
    """Build the fixed Plik design once, outside the sampler scan."""
    prepare, lo, hi, columns = conditional(data, names, center, spec)
    from .multiple_try import select

    if record_means:
        from functools import partial

        if not multiple_try:
            raise ValueError("Foreground means require a multiple-try pool")
        select = partial(select, record_means=True)
    propose = kernel(prepare, lo, hi, score, count, selector=select if multiple_try else None)
    return bind(
        propose,
        seed,
        shift,
        encode,
        decode,
        refresh=refresh,
        multiple_try=multiple_try,
        record_means=record_means,
    ), columns


def for_stream(args, report, names, center, spec, score, shift, encode, decode, *, refresh=None):
    """Bind one retained-sky update for either split HMC or full Verlet."""
    if args.foreground <= 0:
        raise ValueError("Require positive --foreground for a conditional step")
    record_means = getattr(args, "foreground_means", False)
    update, columns = build(
        args.data,
        names,
        center,
        spec,
        score,
        args.foreground,
        args.seed,
        shift,
        encode,
        decode,
        refresh=refresh,
        multiple_try=args.multiple_try,
        record_means=record_means,
    )
    report.update(
        foreground=args.foreground,
        multiple_try=args.multiple_try,
        foreground_means=record_means,
        template_columns=columns,
        retained_columns=refresh is not None,
        spectra="first orbit per block plus one conditional foreground sky",
    )
    return update


def bind(
    propose, seed, shift, encode, decode, *, refresh=None, multiple_try=False, record_means=False
):
    """Compose a conditional independence MH move after each physical transition."""

    def after(
        current, cache, endpoint, accepted, root, diagnostic, *, columns=None, group_offset=None
    ):
        key, z, lp, force, parts = current
        previous, iteration, *stored = cache
        if (refresh is None) != (columns is None) or len(stored) != int(columns is not None):
            raise ValueError("Force refresh and cached columns must be requested together")

        def active(array):
            if group_offset is None:
                return array
            if len(shift) != 2 * len(z) or columns is not None:
                raise ValueError("Expect two endpoint-only groups for the conditional update")
            return jax.lax.dynamic_slice_in_dim(array, group_offset, len(z))

        local_shift = active(shift)
        if z.shape != local_shift.shape or root.shape != (z.shape[1],) * 2:
            raise ValueError("Invalid triangular foreground metric or shift")
        if endpoint.shape != previous.shape or endpoint.shape[0] != len(z):
            raise ValueError("Missing retained spectra for the previous physical states")

        # On HMC rejection the old sky remains current. Only an accepted
        # physical endpoint may replace its chain's retained spectrum.
        cube = jnp.where(accepted[:, None, None], endpoint, previous)
        x, ld = decode(z @ root.T + local_shift)[:2]

        def update():
            keys = active(refresh_keys(seed, iteration, len(shift)))
            y, trial, take, delta, ratio, number, valid, *aux = propose(keys, x, cube, parts)
            if len(aux) != int(multiple_try):
                raise ValueError("Unexpected conditional selection metadata")
            if multiple_try:
                valid &= jnp.all(jnp.isfinite(aux[0]), axis=-1) & jnp.all(
                    aux[0][:, :2] >= 0, axis=-1
                )
            # Since the upper-right block is exactly zero, solve only
            # for the new nuisance coordinates. Each chain has its own local_shift.
            rhs = encode(y, jnp)[:, FIXED:] - local_shift[:, FIXED:]
            rhs -= z[:, :FIXED] @ root[FIXED:, :FIXED].T
            tail = jax.scipy.linalg.solve_triangular(root[FIXED:, FIXED:], rhs.T, lower=True)
            candidate = z.at[:, FIXED:].set(tail.T)
            candidate = jnp.where((number > 0)[:, None], candidate, z)
            roundtrip, proposed_ld = decode(candidate @ root.T + local_shift)[:2]
            code, residual = checks(valid, root, z, candidate, x, y, roundtrip, parts, trial)
            # This ratio is in physical amplitude space. The transformed
            # density below includes the Jacobian for the NEXT HMC move.
            return (
                y,
                trial,
                take,
                delta,
                ratio,
                number.astype(jnp.int32),
                code,
                residual,
                candidate,
                proposed_ld,
                *aux,
            )

        def skip():
            # Reverse launches test the raw HMC orbit only.
            flag = jnp.zeros_like(accepted)
            zero = jnp.zeros_like(lp)
            count = zero.astype(jnp.int32)
            width = 2 + (x.shape[1] - FIXED if record_means else 0)
            aux = (jnp.zeros_like(x[:, :width]),) if multiple_try else ()
            return x, parts, flag, zero, zero, count, count, jnp.zeros_like(x[:, :3]), z, ld, *aux

        y, trial, take, delta, ratio, number, code, residual, candidate, new_ld, *aux = (
            jax.lax.cond(diagnostic, skip, update)
        )
        final_z = jnp.where(take[:, None], candidate, z)
        final_parts = jnp.where(take[:, None], trial, parts)
        final_lp = jnp.where(take, trial.sum(-1) + new_ld, lp)
        extra = dict(
            fg_y=y,
            fg_z=candidate,
            fg_raw=trial,
            fg_ld=new_ld,
            fg_accept=take,
            fg_delta=delta,
            fg_ratio=ratio,
            fg_count=number,
            fg_valid=code == 0,
            fg_check=code,
            fg_residual=residual,
        )
        if multiple_try:
            extra["fg_pool"] = aux[0][:, :2]
            if record_means:
                extra["fg_mean"] = aux[0][:, 2:]
        retained = cube, iteration + 1
        if columns is not None:
            from score import pullback
            from .split_hmc import physical_pullback

            if columns.shape != (6, *cube.shape) or stored[0].shape != columns.shape:
                raise ValueError("Expected six tangent columns per retained sky")
            jac = jnp.where(accepted[None, :, None, None], columns, stored[0])
            retained = (*retained, jac)

            def recompute():
                rows, _, backward = physical_pullback(
                    final_z, root, lambda q: decode(q + local_shift)
                )
                scored, gx, gc = refresh(rows, cube)
                new_force = backward(pullback(gx, gc, jac))
                ok = jnp.all(jnp.abs(scored - final_parts) < 1e-8, axis=1)
                return jnp.where(take[:, None], new_force, force), ok

            force, consistent = jax.lax.cond(
                diagnostic, lambda: (force, jnp.ones_like(take)), recompute
            )
            code |= (~consistent).astype(jnp.int32) << 6
            extra.update(fg_force=force, fg_valid=code == 0, fg_check=code)
        return (key, final_z, final_lp, force, final_parts, *retained), extra

    return after
