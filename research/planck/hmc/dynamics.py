"""Fixed-length BlackJAX Verlet proposals with an explicit force and exact endpoint MH."""

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.mcmc import integrators as bi
from blackjax.mcmc.hmc import flip_momentum
from blackjax.mcmc.proposal import safe_energy_diff, static_binomial_sampling

from target import HIGH, LOW


def coordinates(names, center, scale, spec):
    """Logit on each bounded physical parameter, affine on normals. q=0 at center."""
    limits = list(zip(LOW, HIGH))
    for name in names[6:]:
        p = spec[name]["prior"]
        limits.append(None if p.get("dist") == "norm" else (p["min"], p["max"]))
    mask = np.array([p is not None for p in limits])
    lo, hi = np.array([p if p is not None else (c - 1, c + 1) for p, c in zip(limits, center)]).T
    w = hi - lo
    f = (center - lo) / w
    assert np.all((f > 0) & (f < 1))
    slope = scale / (w * f * (1 - f))
    intercept = np.log(f / (1 - f))

    def encode(x, xp=np):
        frac = (xp.asarray(x) - lo) / w
        frac = xp.where(mask, frac, 0.5)
        return xp.where(mask, (xp.log(frac / (1 - frac)) - intercept) / slope, (x - center) / scale)

    @jax.jit
    def decode(q):
        z = intercept + slope * q
        t = jax.nn.sigmoid(z)
        x = jnp.where(mask, lo + w * t, center + scale * q)
        ld = jnp.where(
            mask, np.log(w * slope) + jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z), np.log(scale)
        )
        dld = jnp.where(mask, slope * (1 - 2 * t), 0.0)
        return x, jnp.sum(ld, axis=-1), jnp.exp(ld), dld

    return encode, decode


def amplitude_coordinates(encode, decode, center, scale):
    """Shear the logits along the high-ell ln(As)-2*tau degeneracy.

    The shift depends only on q_tau. Its derivative vanishes at q=0,
    preserving the pilot metric. Only the first two outputs of decode
    remain valid for coordinate systems with a non-diagonal Jacobian.
    """
    width = HIGH-LOW
    f = (center[:6]-LOW)/width
    bias = np.log(f/(1.-f))
    slope = scale[:6]/(width*f*(1.-f))
    if not (LOW[4] < center[4]+2.*(LOW[3]-center[3]) and
            center[4]+2.*(HIGH[3]-center[3]) < HIGH[4]):
        raise ValueError("The constant attenuated amplitude line must stay inside the prior")

    def offset(tau, u, xp):
        v = (center[4]+2.*(tau-center[3])-LOW[4])/width[4]
        return (xp.log(v)-xp.log1p(-v)-bias[4])/slope[4]-2.*scale[3]*u/scale[4]

    def inverse(x, xp=np):
        q = encode(x, xp)
        delta = offset(x[..., 3], q[..., 3], xp)
        return q - delta[..., None]*xp.asarray(np.eye(1, len(center), 4)[0])

    @jax.jit
    def forward(q):
        tau = LOW[3]+width[3]*jax.nn.sigmoid(bias[3]+q[..., 3]*slope[3])
        v = q.at[..., 4].add(offset(tau, q[..., 3], jnp))
        x, ld, _, _ = decode(v)
        return x, ld, None, None

    return inverse, forward


def precondition(q, c, jac, decode, force, pullback, *, lowe=None, ridge=.35):
    """Fixed metric from local spectral derivatives. No approximate spectrum in the chain."""
    x, _, dx, _ = decode(q)
    dc = jac * dx[:, :6].T[:, :, None, None]

    @jax.jit
    def linear_gradient(v):
        v = jnp.broadcast_to(v, q.shape)
        y, _, dy, dj = decode(q + v)
        cs = c + jnp.einsum("id,dijk->ijk", v[:, :6], dc)
        _, gx, gc = force(y, cs)
        return pullback(gx * dy + dj, gc, dc)

    # Secants of a local force keep the metric construction inexpensive and bounded in memory.
    eps = 0.002
    basis = jnp.eye(q.shape[-1]) * eps
    columns = []
    for d in basis:
        columns.append((linear_gradient(-d) - linear_gradient(d)) / (2 * eps))
    precision = np.stack(columns, axis=-1).mean(axis=0)
    if lowe is not None:
        precision += lowe.curvature(x, c, jac, dx)
    if not np.isfinite(ridge) or ridge <= 0.:
        raise ValueError("The regularization of the proposal precision must be positive")
    eig, U = np.linalg.eigh(0.5 * (precision + precision.T))
    root = (U / np.sqrt(np.maximum(eig, 0.0) + ridge)) @ U.T
    return root, eig


def integrator(value_force):
    """Identity kinetic energy in whitened coordinates. Leading axis indexes chains."""
    kick = bi.euclidean_momentum_update_fn(lambda p: 0.5 * jnp.sum(p**2))

    def drift(q, v, dt, coeff, aux):
        x = q + dt * coeff * v
        true, force = value_force(x)
        return x, true, force, None

    return bi.generalized_two_stage_integrator(
        kick, drift, bi.velocity_verlet_coefficients, bi.format_euclidean_state_output
    )


@jax.jit
def decide(keys, start, end):
    end = flip_momentum(end)

    def energy(s):
        return -s.logdensity + 0.5 * jnp.sum(s.momentum**2, axis=-1)

    delta = safe_energy_diff(energy(start), energy(end))
    chosen, (accept, prob, _) = jax.vmap(static_binomial_sampling)(keys, delta, start, end)
    return chosen, accept, prob, delta


@jax.jit
def refresh(key, q, value, force):
    key, pkey, akey = jax.random.split(key, 3)
    p = jax.vmap(lambda k: jax.random.normal(k, (q.shape[1],), dtype=q.dtype))(
        jax.random.split(pkey, len(q))
    )
    return key, jax.random.split(akey, len(q)), bi.IntegratorState(q, p, value, force)


def trajectory(step, initial, dt, n, interior_step=None):
    """Use the native endpoint force on both sides of the symmetric kick sequence."""
    if n < 1:
        raise ValueError("At least one integration step is required")
    s = initial
    for _ in range(n - 1):
        s = (step if interior_step is None else interior_step)(s, dt)
    return step(s, dt)


def transition(step, state, key, dt, n, *, interior_step=None):
    key, keys, initial = refresh(key, *state)
    s = trajectory(step, initial, dt, n, interior_step)
    chosen, accept, prob, ratio = decide(keys, initial, s)
    nxt = (chosen.position, chosen.logdensity, chosen.logdensity_grad)
    return (
        nxt,
        key,
        dict(
            accept=accept,
            prob=prob,
            delta=ratio,
            p0=initial.momentum,
            p1=s.momentum,
            proposal=s.position,
            tested=s.logdensity,
            proposal_force=s.logdensity_grad,
            keys=keys,
        ),
    )


@jax.jit
def rw_propose(key, z, sigma):
    key, keys, s = refresh(key, z, jnp.zeros(len(z)), jnp.zeros_like(z))
    return key, keys, z + sigma * s.momentum


@jax.jit
def rw_accept(z, logp, proposed, trial, keys):
    delta = safe_energy_diff(-logp, -trial)
    (position, value), (accept, prob, _) = jax.vmap(static_binomial_sampling)(
        keys, delta, (z, logp), (proposed, trial)
    )
    return (
        position,
        value,
        dict(accept=accept, prob=prob, delta=delta, proposal=proposed, tested=trial, keys=keys),
    )
