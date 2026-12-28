"""Fixed-length BlackJAX HMC with a direct joint Boltzmann solve at every drift."""

import jax
import jax.numpy as jnp
from blackjax.mcmc import integrators
from dynamics import decide, refresh

from .bridge import spectrum


def value_force(joint, score, decode, *, independent=True):
    """Return per-chain target values, smooth gradients, components and log Jacobians."""

    def evaluate(z, root, *context):
        sky = spectrum(lambda x: joint(x, *context), independent)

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


def verlet(evaluate):
    """Use the BlackJAX integrator with per-drift diagnostics in the auxiliary slot."""
    kick = integrators.euclidean_momentum_update_fn(lambda p: 0.5 * jnp.sum(p * p))

    def drift(q, v, dt, coefficient, _):
        z = q + dt * coefficient * v
        true, force, parts, ld, x, c = evaluate(z)
        return z, true, force, (parts, ld, x, c)

    def save(q, p, value, force, _, info, __):
        parts, ld, x, c = info
        state = integrators.IntegratorState(q, p, value, force)
        return state, dict(position=q, force=force, parts=parts, ld=ld, trial=x, c=c)

    return integrators.generalized_two_stage_integrator(
        kick, drift, integrators.velocity_verlet_coefficients, save
    )


def block(evaluate, *, steps, count):
    """Scan time sequentially, advancing the leading chain axis together."""
    if min(steps, count) < 1:
        raise ValueError("Use a positive number of steps and transitions")

    def run(state, dt, root, *context):
        step = verlet(lambda y: evaluate(y, root, *context))

        def move(carry, _):
            key, z, value, force, parts = carry
            key, keys, start = refresh(key, z, value, force)
            end, history = jax.lax.scan(lambda s, _: step(s, dt), start, None, length=steps)
            result, accepted, prob, delta = decide(keys, start, end)
            kept = jnp.where(accepted[:, None], history["parts"][-1], parts)
            new = (key, result.position, result.logdensity, result.logdensity_grad, kept)
            trace = dict(
                **history,
                accepted=accepted,
                prob=prob,
                delta=delta,
                keys=keys,
                p0=start.momentum,
                p1=end.momentum,
                retained=kept,
                logp=result.logdensity,
                z=result.position,
            )
            return new, trace

        return jax.lax.scan(move, state, None, length=count)

    return run
