"""Full optical map for a moving-grid batch of primordial transfer functions."""

import jax
import jax.numpy as jnp
from abcmb.utils.batching import jvp_stage

from . import angular_blocks, angular_columns, angular_ffi, lens_map, radial


def build(ss, method, dual, *, launcher=angular_ffi.launcher):
    """Keep physical tangents grouped across the interpolation/lensing boundary."""
    if method not in ("factored", "separate", "fused"):
        raise ValueError("Unknown full-angle method")
    nout = len(ss.ells)
    binding = None
    if method == "fused":
        binding = launcher(7 if dual else 1)
    evaluate = None if dual or binding is None else angular_ffi.differentiated(binding)

    def project(context, primals, tangent):
        if (tangent is not None) != dual:
            raise ValueError("Missing or unexpected transfer tangents")
        geom, maps = context
        lens = lens_map.LinearLens(ss, maps)

        def powers(transfer, history, bg, params):
            raw = radial.node_spectra(ss, transfer, params)
            smooth = jnp.matmul(raw, maps.multipoles.T, precision="highest")
            pp = lens_map.potential(lens, ss.lensing_ells, history, bg, params)
            return smooth, pp

        (raw, pp), dots = jvp_stage(jax.vmap(powers), primals, tangent)

        def sky(spectra):
            c = spectra[..., ss.ells - 2]
            return jnp.pad(c, [(0, 0)] * (c.ndim - 1) + [(2, 0)]) * (2.7255e6) ** 2

        if method == "fused" and dual:
            if dots[0].shape != (6, *raw.shape) or dots[1].shape != (6, *pp.shape):
                raise ValueError("The joint CUDA path requires six physical directions")
            inputs = jax.tree.map(lambda v, d: jnp.concatenate((v[None], d)), (raw, pp), dots)

            def one_pair(r, p):
                return sky(angular_columns.apply(geom, r, p, nout, binding))

            result = jax.vmap(one_pair, in_axes=1, out_axes=1)(*inputs)
            return result[0], result[1:]

        def one(r, p):
            t, x, e, _, b = angular_blocks.correlate(
                geom, r, p, nout, separate=method != "factored", response=dual, kernel=evaluate
            )
            return sky(jnp.stack((t, e, b, x)))

        return jvp_stage(jax.vmap(one), (raw, pp), dots)

    return project
