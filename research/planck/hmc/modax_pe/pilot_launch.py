"""Build an endpoint-only physical scan with a fixed pilot response."""

import jax
import jax.numpy as jnp
import numpy as np

from .direct_hmc import block
from .measure import digest, save, snapshot, timed
from .pilot_kicks import fixed_pullback, pilot_response, refreshed, scored, symmetric
from .run_stream import advance


def launch(
    args,
    report,
    device,
    value,
    arrays,
    shift,
    decode,
    score,
    lowe,
    root,
    origin,
    compile_call,
    jac,
    after,
):
    if after is None or args.steps != 1 or not args.separate_foreground or not args.pilot_kicks:
        raise ValueError("Pilot kicks require a single nine-coordinate rotation with foreground MH")
    root = jnp.asarray(root)
    z = jnp.zeros_like(shift)
    center = None
    if args.linear_response:
        from .response_basis import expand

        basis, info = expand(decode(shift[: jac.shape[1]])[0], jac)
        template = jax.device_put(basis, device)
        report["linear_response"] = info
        center = info["center"]
    else:
        template = pilot_response(jac)
    if not bool(jnp.isfinite(template).all()):
        raise ArithmeticError("Invalid pilot response")
    report.update(
        pilot_response_sha256=digest(template),
        pilot_ode_directions=4,
        kick_ode_directions=0,
        response_points=jac.shape[1],
        proposal_precision=(
            "Physical sky with position-dependent mixed-pilot response"
            if args.linear_response
            else "Physical sky with a fixed mixed-precision pilot response"
        ),
    )

    def physical(q):
        return decode(q + shift)

    kick = fixed_pullback(physical, score, lowe, center=center)

    def endpoint(q, b, table):
        rows = physical(q @ b.T)[0]
        return scored(kick, q, b, value(rows[:, :6], table), template)

    def target(q, b, table):
        x, ld = physical(q @ b.T)[:2]
        sky = value(x[:, :6], table)
        c = sky[0] if isinstance(sky, tuple) else sky
        return score(x, c), ld, x, sky

    inputs = z, root, arrays
    call, report["target_build"] = compile_call(target, inputs)
    (parts, ld, x, sky), report["target_cost"] = timed(call, inputs, args.warm)
    extra = {}
    if isinstance(sky, tuple):
        c, extra["radial_scale"] = sky
    else:
        c = sky
    del call
    force_inputs = z, root, c, template
    call, report["force_build"] = compile_call(kick, force_inputs)
    (tested, logdet, points, g), report["force"] = timed(call, force_inputs, args.warm)
    del call
    np.testing.assert_allclose(points, x, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(tested, parts, rtol=0, atol=1.0e-8)
    np.testing.assert_allclose(logdet, ld, rtol=0, atol=1.0e-12)
    logp = parts.sum(-1) + ld
    if not bool(jnp.isfinite(logp).all() & jnp.isfinite(c).all() & jnp.isfinite(g).all()):
        raise ArithmeticError("Invalid pilot force or physical endpoint")
    save(
        args.out,
        "initial",
        z=z,
        force=g,
        value=logp,
        parts=parts,
        x=x,
        c=c,
        ld=ld,
        template=template,
        **extra,
    )
    state = jax.random.PRNGKey(args.seed), z, logp, g, parts, c, jnp.asarray(0, jnp.int32)
    snapshot(args.out, report)
    print(
        "Pilot pullback and physical target seconds",
        report["force"]["median_s"],
        report["target_cost"]["median_s"],
        flush=True,
    )
    orbit = symmetric(jnp.asarray(origin), endpoint)
    control = block(
        None, steps=1, count=args.block, orbit=orbit, after=refreshed(after, kick, template)
    )
    report["pipeline_rounds"] = bool(args.pipeline_rounds)
    if args.pipeline_rounds:
        from . import round_pipeline

        kernel = round_pipeline.block(
            args.block,
            shift,
            jnp.asarray(origin),
            decode,
            score,
            lowe,
            after,
            template,
            center,
            value,
        )
    else:
        kernel = control
    advance(
        args,
        report,
        state,
        (root, arrays),
        kernel,
        device,
        physical,
        compile_call,
        round_control=control if args.pipeline_rounds == "measure" else None,
    )
