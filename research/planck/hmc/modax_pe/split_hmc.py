"""Direct-force HMC with an analytic Gaussian flow and a value-only endpoint.

In whitened variables H0 = (||z - m||^2 + ||p||^2) / 2. Between exact
rotations of H0, kick by the residual score g(z) + z - m. The force can be
approximate because a symmetric composition is reversible and each kick
has unit Jacobian. Acceptance always uses the supplied endpoint function.
"""

import jax
import jax.numpy as jnp
from blackjax.mcmc.integrators import IntegratorState


# A physical force evaluation is the only quantity sampled at this grid.
# The continuous state, rotations, momentum and both MH targets remain FP64.
KICK_SCALE = 2**24


def probe(position):
    """Round an interior force query before applying the coordinate map."""
    if position.dtype != jnp.float64:
        raise ValueError("Force probes require double precision sampler coordinates")
    return jnp.rint(position * KICK_SCALE) / KICK_SCALE


def grid_force(evaluate):
    """Evaluate the physical derivative at a nearby point without differentiating rounding."""

    def run(z, *args):
        return evaluate(probe(z), *args)

    return run


def physical_pullback(position, root, decode):
    """Transform a physical score and the log-Jacobian response into the fixed metric."""

    def transform(z):
        return decode(z @ root.T)[:2]

    (rows, logdet), backward = jax.vjp(transform, position)

    def map_force(gradient):
        if gradient.shape != rows.shape or logdet.shape != (len(rows),):
            raise ValueError("Expected one physical gradient and log Jacobian per chain")
        return backward((gradient, jnp.ones_like(logdet)))[0]

    return rows, logdet, map_force


def contracted(joint, decode):
    """Use a single optical cotangent after the forward ODE sensitivities."""

    def kick(position, root, arrays):
        rows, logdet, map_force = physical_pullback(position, root, decode)
        spectra, parts, gradient = joint(rows, arrays, contract=True)
        if parts.shape != (len(rows), 4):
            raise ValueError("Expected Plik, Commander, SimAll and the prior")
        return parts.sum(-1) + logdet, map_force(gradient), parts, logdet, rows, spectra

    return kick


def rotate(z, p, center, angle):
    """The exact flow of unit-frequency independent oscillators."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    u = z - center
    return center + c * u + s * p, -s * u + c * p


def split(center, force, endpoint):
    """Create one orbit for direct_hmc.block, with no gradient on the MH branch.

    The first n entries of the trajectory are the positions of n physical
    kicks. Only the last (n+1) entry is a target evaluation. The zero in
    its gradient slot is an unused placeholder, never used for a kick.
    """

    def orbit(initial, dt, steps, root, *context):
        z = initial.position
        if steps < 1 or center.shape != z.shape:
            raise ValueError("Provide one origin per chain and at least one physical kick")

        def step(pair, _):
            x, p = rotate(*pair, center, dt * 0.5)
            _, g, parts, ld, trial, c = force(x, root, *context)
            p = p + dt * (g + (x - center))
            record = dict(position=x, force=g, parts=parts, ld=ld, trial=trial, c=c)
            return rotate(x, p, center, dt * 0.5), record

        (end, momentum), trace = jax.lax.scan(step, (z, initial.momentum), None, length=steps)
        parts, ld, trial, c = endpoint(end, root, *context)
        if parts.shape != (len(z), 4):
            raise ValueError("Require four true score components")
        dummy = jnp.zeros_like(end)
        state = IntegratorState(end, momentum, parts.sum(-1) + ld, dummy)
        last = dict(position=end, force=dummy, parts=parts, ld=ld, trial=trial, c=c)
        return state, jax.tree.map(
            lambda seq, final: jnp.concatenate((seq, final[None])), trace, last
        )

    return orbit
