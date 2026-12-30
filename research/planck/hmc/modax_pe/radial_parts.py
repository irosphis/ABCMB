"""Time the components of a full moving optical projection at fixed histories.

Each call uses the first physical pair of a new group of eight. These
deliberately synchronized boundaries are absent from the production graph.
"""

import jax
import jax.numpy as jnp
import numpy as np

from projection import channels, lens_map, radial
from .measure import measured
from .regime_cost import order
from .tail_work import RECIPROCALS, method


def probe(ss, decode, labels=RECIPROCALS):
    source = channels.source(ss)
    waves = ss.k_axis_transfer
    moves = {name: jax.jit(radial.make_call(1, method(name))) for name in labels}

    @jax.jit
    def prepare(h, t, z):
        pt, _ = decode(h, t, z, None)
        fields, chi = jax.vmap(lambda a, b, p: source(ss, a, b, p))(pt, *z)
        return pt, fields[None], chi[None]

    @jax.jit
    def powers(transfers, params):
        return jax.vmap(lambda tr, p: radial.node_spectra(ss, tr, p))(transfers, params)

    @jax.jit
    def potential(table, z, maps):
        lens = lens_map.LinearLens(ss, maps)
        return jax.vmap(lambda pt, bg, p: lens_map.potential(lens, ss.lensing_ells, pt, bg, p))(
            table, *z
        )

    @jax.jit
    def correlate(raw, pp, context):
        def one(unlensed, phi):
            tt, te, ee, _, bb = lens_map.with_potential(ss, context, unlensed, phi)
            return jnp.pad(jnp.stack((tt, ee, bb, te)), ((0, 0), (2, 0))) * (2.7255e6) ** 2

        return jax.vmap(one)(raw, pp)

    def profile(i, h, t, bg, contexts, reference):
        _, angular, _ = contexts["packed"]
        z = jax.tree.map(lambda x: x[:2], bg[0])
        inputs = (h[:1, :2], t[:1, :2], z)
        data = {}
        for _ in range(2 if i == 0 else 1):
            (pt, f, chi), data["sources_s"] = measured(prepare, *inputs)
            current = {}
            for name in order(i, labels):
                current[name], data[name + "_s"] = measured(
                    moves[name], f, chi, waves, *contexts[name][0]
                )
            raw, data["power_s"] = measured(powers, current["packed"][0], z[1])
            pp, data["potential_s"] = measured(potential, pt, z, angular[1])
            c, data["angular_s"] = measured(correlate, raw, pp, angular)
        if not all(bool(jnp.isfinite(a).all()) for a in (*current.values(), c)):
            raise ArithmeticError("Nonfinite radial stage")
        delta = np.asarray(c) - np.asarray(reference[:2])
        ell = np.arange(delta.shape[-1])
        data["max_Dl"] = float(np.max(abs(delta) * ell * (ell + 1) / (2 * np.pi)))
        if data["max_Dl"] > 1.0e-5:
            raise ArithmeticError("Disagreement between staged and complete projection")
        data["transfer_differences"] = {}
        for name in labels[1:]:
            data["transfer_differences"][name] = float(
                jnp.max(abs(current[name] - current["packed"]))
            )
        return data

    return profile
