"""Experimental tridiagonal and four-channel factorization of the scalar LCDM RHS."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Feedback(NamedTuple):
    lower: jax.Array
    diagonal: jax.Array
    upper: jax.Array
    response: jax.Array
    channels: jax.Array
    frozen: jax.Array


def layout(pe):
    """Identify the three fluid correction rows and nine hierarchy inputs."""
    massive = pe.species_list[pe.species_dict["MassiveNeutrino"]]
    start, stride = massive.first_idx, massive.num_ells_per_bin
    if not massive.three_efa_ktau_trigger or massive.num_equations != 3*stride + 3:
        raise ValueError("Expected three massive neutrino bins and the three fluid corrections")
    src = start + (stride*np.arange(3)[:, None] + np.arange(3)).ravel()
    return src, start + 3*stride + np.arange(3)


def assemble(pe, t, k, switch, bg, params):
    """Extract three local diagonals and four independent sources without a dense Jacobian.

    The velocity difference uses the *substituted* photon velocity under RSA.
    Frozen massive-neutrino moments still drive the three fluid corrections.
    Only the standard 103-variable scalar configuration is supported.
    """
    by_name = pe.species_dict
    species = pe.species_list
    massive = species[by_name["MassiveNeutrino"]]
    baryon = species[by_name["Baryon"]]
    photon = species[by_name["Photon"]]
    n = 1 + sum(s.num_equations for s in species)
    if n != 103 or not photon.use_rsa or len(species) != 6:
        raise ValueError("Expected the standard LCDM hierarchy with RSA")
    src, _ = layout(pe)
    velocity_b = baryon.first_idx + 1
    velocity_g = photon.first_idx + 1
    sigma = photon.first_idx + 2
    offset = photon.num_F_ell_modes
    first = photon.first_idx + offset
    rsa = t > switch
    fluid = k * bg.tau(t) > massive.three_efa_ktau_trigger
    args = bg, params, species, by_name
    opacity = 1. / bg.aH(t, params) / bg.tau_c(t, params)
    zero = jnp.zeros(n, k.dtype)
    zero4 = jnp.zeros(4, k.dtype)

    def polarization(y):
        return 2*y[sigma] + y[first] + y[first+2]

    def sources(y):
        h, eta, substituted = pe.get_metric_derivatives(k, t, y, bg, params, rsa)
        slip = substituted[velocity_g] - y[velocity_b]
        return jnp.stack((h, eta, slip, polarization(y)))

    def corrections(moments):
        y = zero.at[src].set(moments)
        return massive.y_prime(k, t, 0., 0., y, args)[-3:]

    def separated(y, taps):
        h, eta, slip, pol = taps
        rows = [eta[None]]
        for s in species:
            local = y
            if s is baryon:
                local = y.at[velocity_g].set(y[velocity_b] + slip)
            if s is photon:
                local = y.at[velocity_b].set(y[velocity_g] - slip)
            if s is massive:
                local = y.at[src].set(jnp.where(fluid, 0., y[src]))
            f = s.y_prime(k, t, h, eta, local, args)
            if s is photon:
                # Replace only the Thomson source. All diagonal damping
                # and adjacent free-streaming terms stay in the local block.
                change = opacity * (pol - polarization(y))
                f = f.at[2].add(0.05 * change)
                f = f.at[offset].add(0.5 * change)
                f = f.at[offset+2].add(0.1 * change)
            if s.use_rsa:
                f = jnp.where(rsa, 0., f)
            rows.append(f)
        return jnp.concatenate(rows)

    # Three noncolliding directions for a tridiagonal operator.
    idx = np.arange(n)
    # Match compressed_jacobian's JAX 0.8.1 workaround. Without the
    # barrier, nested vmaps corrupt photon temperature entries 8 to 15.
    seed = jax.lax.optimization_barrier(jnp.asarray(np.eye(3)[idx % 3].T, k.dtype))
    vals = jax.vmap(lambda y: separated(y, zero4))(seed)
    lower = vals[(idx - 1) % 3, idx].at[0].set(0.)
    diagonal = vals[idx % 3, idx]
    upper = vals[(idx + 1) % 3, idx].at[-1].set(0.)
    taps = jax.lax.optimization_barrier(jnp.eye(4, dtype=k.dtype))
    response = jax.vmap(lambda u: separated(zero, u))(taps).T
    return Feedback(lower, diagonal, upper, response, jax.jacrev(sources)(zero),
                    jax.jacrev(corrections)(zero[src]))


def apply(a, rhs, indices):
    """Apply the unscaled operator to one or several right-hand sides."""
    src, dest = indices
    local = a.diagonal[:, None] * rhs
    local = local + a.lower[:, None] * jnp.roll(rhs, 1, axis=0)
    local = local + a.upper[:, None] * jnp.roll(rhs, -1, axis=0)
    local = local.at[dest].add(a.frozen @ rhs[src])
    return local + a.response @ (a.channels @ rhs)


def elimination(lower, diag, upper):
    """Eliminate both neighbours at each stride, across all RHS columns.

    All local LCDM chains are shorter than 32. Reject an unsupported
    longer chain or unsafe pivot with a nonfinite result.
    """
    sweeps = []
    invalid = jnp.any((diag <= 0) | ~jnp.isfinite(diag))
    for distance in (1, 2, 4, 8, 16):
        left = -lower / jnp.roll(diag, distance)
        right = -upper / jnp.roll(diag, -distance)
        diag = diag + left*jnp.roll(upper, distance) + right*jnp.roll(lower, -distance)
        lower = left * jnp.roll(lower, distance)
        upper = right * jnp.roll(upper, -distance)
        sweeps.append((left, right))
        invalid |= jnp.any((diag <= 0) | ~jnp.isfinite(diag))
    invalid |= jnp.any((lower != 0.) | (upper != 0.))
    return tuple(sweeps), jnp.where(invalid, jnp.nan, diag)


def reduce_columns(sweeps, rhs):
    """Apply a parallel elimination to one or more columns."""
    for level, (left, right) in enumerate(sweeps):
        offset = 1 << level
        rhs = (rhs + left[:, None]*jnp.roll(rhs, offset, axis=0)
               + right[:, None]*jnp.roll(rhs, -offset, axis=0))
    return rhs


def parallel_tridiagonal(lower, diag, upper, rhs):
    sweeps, diagonal = elimination(lower, diag, upper)
    return reduce_columns(sweeps, rhs) / diagonal[:, None]


def solve(a, scale, rhs, indices, *, parallel=False):
    """Solve (I - scale A)x=b with a tridiagonal solve and a 4x4 correction.

    The frozen block maps identity rows into the fluid correction equations.
    When it is nonzero the nine source slopes are simply the incoming RHS.
    """
    src, dest = indices
    columns = jnp.concatenate((rhs, scale*a.response), axis=1)
    columns = columns.at[dest].add(scale * (a.frozen @ columns[src]))
    tri = parallel_tridiagonal if parallel else jax.lax.linalg.tridiagonal_solve
    solved = tri(-scale*a.lower, 1. - scale*a.diagonal, -scale*a.upper, columns)
    z, w = solved[:, :-4], solved[:, -4:]
    core = jnp.eye(4, dtype=rhs.dtype) - a.channels @ w
    return z + w @ jnp.linalg.solve(core, a.channels @ z)
