"""Fixed-length BlackJAX HMC with a direct joint Boltzmann solve at every drift."""

import jax
import jax.numpy as jnp
from blackjax.mcmc import integrators
from dynamics import decide, refresh

from .bridge import spectrum


def value_force(joint, score, decode, *, independent=True, lowe=None):
    """Return true target values, proposal forces, components and log Jacobians.

    An optional SimAll secant only changes the force. Its pullback includes
    the response of the calibration parameter as well as the EE spectrum.
    """
    if lowe is not None:
        from score import make_force

        proposal = make_force(score, lowe)

    def evaluate(z, root, *context):
        sky = spectrum(lambda x: joint(x, *context), independent)

        if lowe is not None:

            def forward(u):
                x, ld, _, _ = decode(u @ root.T)
                return x, ld, sky(x[:, :6])

            (x, ld, c), reverse = jax.vjp(forward, z)
            parts, gx, gc = proposal(x, c)
            if parts.shape != (len(z), 4):
                raise ValueError("Expected Plik, Commander, raw SimAll and the prior")
            (force,) = reverse((gx, jnp.ones_like(ld), gc))
            return parts.sum(-1) + ld, force, parts, ld, x, c

        def objective(u):
            x, ld, _, _ = decode(u @ root.T)
            c = sky(x[:, :6])
            parts = score(x, c)
            if parts.shape != (len(u), 4):
                raise ValueError("Expected Plik, Commander, raw SimAll and the prior")
            # Only the third component has a discrete derivative. Return its exact
            # value in the acceptance target while excluding it from every kick.
            smooth = parts[:, 0] + parts[:, 1] + parts[:, 3] + ld
            return jnp.sum(smooth), (parts.sum(-1) + ld, parts, ld, x, c)

        (_, (value, parts, ld, x, c)), force = jax.value_and_grad(objective, has_aux=True)(z)
        return value, force, parts, ld, x, c

    return evaluate


def column_force(joint, score, decode, *, lowe=None, retain_columns=False):
    """Contract independent spectral columns before differentiating the coordinates.

    No linearization or transpose crosses the Boltzmann solver. Each drift
    computes the physical sky and its six tangents in the same integration.
    """
    from score import make_force, pullback
    from .split_hmc import physical_pullback

    proposal = make_force(score, lowe)

    def evaluate(z, root, *context):
        rows, ld, backward = physical_pullback(z, root, decode)
        c, columns = joint(rows[:, :6], *context)
        if c.ndim != 3 or len(c) != len(rows) or columns.shape != (6, *c.shape):
            raise ValueError("Expected six independent spectral columns for each physical row")
        parts, gx, gc = proposal(rows, c)
        if parts.shape != (len(rows), 4):
            raise ValueError("Expected Plik, Commander, raw SimAll and the prior")
        g = backward(pullback(gx, gc, columns))
        result = parts.sum(-1) + ld, g, parts, ld, rows, c
        return (*result, columns) if retain_columns else result

    return evaluate


def verlet(evaluate):
    """Use the BlackJAX integrator with per-drift diagnostics in the auxiliary slot."""
    kick = integrators.euclidean_momentum_update_fn(lambda p: 0.5 * jnp.sum(p * p))

    def drift(q, v, dt, coefficient, _):
        z = q + dt * coefficient * v
        true, force, parts, ld, x, c, *columns = evaluate(z)
        return z, true, force, (parts, ld, x, c, *columns)

    def save(q, p, value, force, _, info, __):
        parts, ld, x, c, *columns = info
        state = integrators.IntegratorState(q, p, value, force)
        record = dict(position=q, force=force, parts=parts, ld=ld, trial=x, c=c)
        if columns:
            (record["columns"],) = columns
        return state, record

    return integrators.generalized_two_stage_integrator(
        kick, drift, integrators.velocity_verlet_coefficients, save
    )


def complete(key, keys, start, end, history, parts, root, after, tail, enabled, columns=None):
    """Resolve the HMC and optional foreground tests in either scan layout."""
    result, accepted, prob, delta = decide(keys, start, end)
    kept = jnp.where(accepted[:, None], history["parts"][-1], parts)
    new = (key, result.position, result.logdensity, result.logdensity_grad, kept)
    extra = {}
    if after is not None:
        new, extra = after(new, tail, history["c"][-1], accepted, root, enabled, columns=columns)
    trace = dict(
        **extra,
        accepted=accepted,
        prob=prob,
        delta=delta,
        keys=keys,
        p0=start.momentum,
        p1=end.momentum,
        retained=new[4],
        logp=new[2],
        z=new[1],
    )
    return new, trace


def block(evaluate, *, steps, count, interior=None, orbit=None, after=None, drift_queue=None):
    """Batch chains along the leading axis and advance time sequentially.

    Optionally use a second deterministic force only on internal points.
    The endpoint forces and target values are always from evaluate. The
    same sequence of force policies applies on the reversed orbit.
    Alternatively, an explicit orbit can supply the full reversible map.
    """
    if drift_queue is not None:
        if evaluate is not None or orbit is not None or after is None or interior is not None:
            raise ValueError(
                "Queued direct trajectories require conditional updates and a single integrator"
            )
    elif (orbit is None) == (evaluate is None) or (orbit is not None and interior is not None):
        raise ValueError("Choose the Verlet force path or a single explicit orbit")
    if after is not None and interior is not None:
        raise ValueError("Use a split orbit or a direct trajectory with retained columns")
    if min(steps, count) < 1:
        raise ValueError("Use a positive number of steps and transitions")

    if interior is not None and steps < 2:
        raise ValueError("A separate interior force needs at least two drifts")

    def run(state, dt, root, *context, launches=None):
        if orbit is None and drift_queue is None:
            step = verlet(lambda y: evaluate(y, root, *context))
        if interior is not None:
            inner = verlet(lambda y: interior(y, root, *context))

        def move(carry, launch):
            key, z, value, force, parts = carry[:5]
            enabled = jnp.asarray(False)
            key, keys, start = refresh(key, z, value, force)
            if launch is not None:
                # Diagnostic launches are supplied after the final checkpoint.
                # A false flag leaves every fresh draw and retained state intact.
                enabled, initial, components = launch
                start, parts = jax.tree.map(
                    lambda a, b: jnp.where(enabled, b, a),
                    (start, parts),
                    (initial, components),
                )
            columns = None
            if drift_queue is not None:
                if len(carry) != 8 or len(context) != 1:
                    raise ValueError("Expected optical arrays and retained derivatives")
                end, history, columns = drift_queue(start, dt, steps, root, context[0], carry[7])
            elif orbit is not None:
                result = orbit(start, dt, steps, root, *context)
                if len(carry) == 8:
                    end, history, columns = result
                else:
                    end, history = result
            elif after is not None:
                if len(carry) != 8:
                    raise ValueError("Direct conditional updates require retained sky derivatives")

                def drift(pair, _):
                    new_state, raw = step(pair[0], dt)
                    return (new_state, raw.pop("columns")), raw

                # The final six columns suffice. Never stack this tensor over
                # leapfrog drifts or sampling iterations.
                (end, columns), history = jax.lax.scan(drift, (start, carry[7]), None, length=steps)
            elif interior is None:
                end, history = jax.lax.scan(lambda s, _: step(s, dt), start, None, length=steps)
            else:
                mid, prefix = jax.lax.scan(lambda s, _: inner(s, dt), start, None, length=steps - 1)
                end, last = step(mid, dt)
                history = jax.tree.map(
                    lambda a, b: jnp.concatenate((a, b[None]), axis=0), prefix, last
                )
            new, summary = complete(
                key, keys, start, end, history, parts, root, after, carry[5:], enabled, columns
            )
            trace = dict(**history, **summary)
            return new, trace

        return jax.lax.scan(move, state, launches, length=count)

    return run
