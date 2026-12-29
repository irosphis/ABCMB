"""A smooth partition of the physical wavenumber integral for the shared projector."""

import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import bessel
from abcmb.utils.batching import jvp_stage

from . import channels
from .operator_table import radial_grid
from .radial import make_call, radial_data


def blue(q, edge):
    """The two weights add to unity in physical wavenumber space."""
    t = jnp.clip(2 * q / edge - 1, 0.0, 1.0)
    return t * t * t * (10 + t * (-15 + 6 * t))


def integral(tr, k, pivot, p, window):
    t, e = tr
    spectrum = 4 * jnp.pi * p["A_s"] * (k / pivot) ** (p["n_s"] - 1) / k
    return jnp.trapezoid(jnp.stack((t * t, t * e, e * e)) * (spectrum * window), k, axis=-1)


def nodes(ss, tr, small, s, p):
    """Native and rescaled trapezoids meet with zero end weight on the native tail."""
    k = ss.k_axis_transfer
    low = k[: small.shape[-1]]
    q = k / s
    big = integral(tr, q, ss.k_pivot, p, blue(q, low[-1]))
    exact = integral(small, low, ss.k_pivot, p, 1 - blue(low, low[-1]))
    return big.at[:, : exact.shape[1]].add(exact)


def make(ss, ref_chi, settings, *, width=128, cuda=True, tau_only=False):
    """Use a small moving integral for the large-scale modes at all physical times."""
    if not 2 <= width <= len(ss.k_axis_transfer):
        raise ValueError("Expected a nonempty long-wave interval")
    k = ss.k_axis_transfer[:width]
    x_max = float(k[-1]) * float(ref_chi[0]) * (1 + settings.margin)
    ids = ss.lensing_ells_indices
    x_min = np.min(
        np.stack([np.asarray(getattr(bessel, f"xphi{i}_tab")[0, ids]) for i in range(3)]), axis=0
    )
    nl = int(np.flatnonzero(x_min <= np.nextafter(x_max, np.inf))[-1]) + 1
    width_c = int(np.flatnonzero(np.any(np.asarray(ss.k_node_matrix[:width]), axis=0))[-1]) + 1
    specs = tuple(a[:nl] for a in radial_data(ss)) if cuda else ()

    def fields(pt, bg, p):
        rough, chi, measure = channels.coarse(ss, pt, bg, p)
        fine = jnp.matmul(
            rough[..., :width_c], ss.k_node_matrix[:width, :width_c].T, precision="highest"
        )
        sources = channels.combine(fine, k, ss.scale_pol) * measure[None, :, None]
        return sources, chi

    if cuda:
        kernels = {n: make_call(n) for n in ((1, 2, 5) if tau_only else (1, 5))}

        def run(data, z, dz, pt, dpt):
            (f, r), dots = jvp_stage(jax.vmap(fields), (pt, *z), None if dz is None else (dpt, *dz))
            u, v = f[None], r[None]
            if dots is not None:
                u = jnp.concatenate((u, dots[0]), axis=0)
                v = jnp.concatenate((v, dots[1]), axis=0)
            return kernels[len(u)](u, v, k, *data)
    else:

        def direct(pt, bg, p):
            f, r = fields(pt, bg, p)
            vals = radial_grid(ids[:nl], k, r)
            prod = jnp.einsum("lckt,ctk->clk", vals, f, precision="highest")
            return jnp.stack((prod[:3].sum(0), prod[3]))

        def run(data, z, dz, pt, dpt):
            tr, dtr = jvp_stage(jax.vmap(direct), (pt, *z), None if dz is None else (dpt, *dz))
            return tr[None] if dtr is None else jnp.concatenate((tr[None], dtr))

    return specs, run
