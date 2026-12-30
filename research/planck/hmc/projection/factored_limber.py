"""Stream the ABCMB linear lensing integral in two separable power moments."""

import jax
import jax.numpy as jnp

from .lens_map import hermite


def history(lens, ells, pt, bg, params):
    """Prepare all scalar weights and density histories before evaluating k for each ell."""
    if lens.nonlinear or lens.n_lna_lensing < 2:
        raise ValueError("Expected linear lensing on at least two times")
    times = jnp.linspace(bg.lna_rec, 0.0, lens.n_lna_lensing)
    dt = jnp.diff(times)
    weights = 0.5 * (jnp.pad(dt, (1, 0)) + jnp.pad(dt, (0, 1)))
    last = bg.tau0 - bg.tau(bg.lna_rec)
    lam = ells + 0.5
    index = params["n_s"] - 1.0
    norm = 18.0 * jnp.pi**2 * params["A_s"] * (lam / lens.k_pivot) ** index / lam**3
    om = params["omega_m"] / params["h"] ** 2
    rad = params["omega_r"] / params["h"] ** 2
    vac = params["omega_Lambda"] / params["h"] ** 2

    def prepare(t, w):
        at = jnp.where(t < 0.0, t, times[-2])
        chi = bg.tau0 - bg.tau(at)
        aH = bg.aH(at, params)
        z = 1.0 / jnp.exp(at) - 1.0
        matter = om * (1.0 + z) ** 3
        fraction = matter / (matter + rad * (1.0 + z) ** 4 + vac)
        window = (last - chi) / last / chi
        factor = w * (chi / aH) * window**2 * fraction**2 * aH**4 * chi ** (-index)
        # ABCMB Pk_lin round-trips through z before time interpolation.
        q = -jnp.log(1.0 + z)
        delta = jax.vmap(lambda y: jnp.interp(q, pt.lna, y), in_axes=1)(pt.delta_m)
        return chi, jnp.where(t < 0.0, factor, 0.0), delta

    return jax.vmap(prepare)(times, weights), norm


def potential(lens, ells, pt, bg, params, *, tile=25, tilt_moment=False):
    """Preserve all angles and times, and the high-k logarithmic tail."""
    if type(tile) is not int or tile < 1:
        raise ValueError("Expected a positive time tile")
    tile = min(tile, lens.n_lna_lensing)
    (chi, weight, density), norm = history(lens, ells, pt, bg, params)
    lam = ells + 0.5
    log_l = jnp.log(lam)
    nodes = pt.k[: lens.n]
    log_nodes = jnp.log(pt.k[lens.n - 1 :])
    low = jnp.log(nodes[0])

    def evaluate(chi, weight, delta):
        distance = jnp.log(chi)
        k = lam / chi
        log_q = log_l - distance
        clipped = jnp.clip(log_q, low, log_nodes[0])
        values, slopes = lens.maps.refine(delta[: lens.n] / nodes**2)
        # The interior spline interpolates delta/k^2. The power
        # uses the physical (unclipped) k in the denominator.
        inside = hermite(lens.x, values, slopes, clipped)
        inside *= (jnp.clip(k, nodes[0], nodes[-1]) / k) ** 2
        # Above the last CMB node, only the matter-only knots and
        # the last shared node can participate in the original lookup.
        log_delta = jnp.log(jnp.abs(delta[lens.n - 1 :]))
        high = jnp.exp(jnp.interp(log_q, log_nodes, log_delta) - 2.0 * log_q)
        scaled = jnp.where(k <= nodes[-1], inside, high)
        return weight * scaled**2, distance

    def group(inputs):
        integrand, ld = jax.vmap(evaluate)(*inputs)
        power = jnp.sum(integrand, axis=0)
        if not tilt_moment:
            return power
        return power, jnp.sum(integrand * ld[:, None], axis=0)

    # Sum within each tile before retaining a result. Pad by replaying
    # a finite non-observer row with zero quadrature weight.
    def pad(a, constant=None):
        n = (-len(chi)) % tile
        if n:
            extra = jnp.broadcast_to(
                a[0] if constant is None else jnp.asarray(constant, a.dtype), (n, *a.shape[1:])
            )
            a = jnp.concatenate((a, extra))
        return a.reshape(-1, tile, *a.shape[1:])

    partial = jax.lax.map(group, (pad(chi), pad(weight, 0.0), pad(density)))
    summed = jax.tree.map(lambda a: norm * jnp.sum(a, axis=0), partial)
    if not tilt_moment:
        return summed
    value, moment = summed
    return value, jnp.log(lam / lens.k_pivot) * value - moment
