"""Direct-force HMC with an analytic Gaussian flow and a value-only endpoint.

In whitened variables H0 = (||z - m||^2 + ||p||^2) / 2. Between exact
rotations of H0, kick by the residual score g(z) + z - m. The force can be
approximate because a symmetric composition is reversible and each kick
has unit Jacobian. Acceptance always uses the supplied endpoint function.
"""

import jax
import jax.numpy as jnp
from blackjax.mcmc.integrators import IntegratorState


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
