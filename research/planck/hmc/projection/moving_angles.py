"""Full optical map for a moving-grid batch of primordial transfer functions."""

import jax
import jax.numpy as jnp
from abcmb.utils.batching import jvp_stage

from . import (
    angular,
    angular_blocks,
    angular_columns,
    angular_ffi,
    lens_map,
    limber_sweep,
    radial,
)
from .options import ANGLE_MAPS, BATCHED_ANGLES, COMPACT_ANGLES


def chunks(fn, width, inputs):
    """Apply one width-limited map to physical sky data with a single batch axis."""
    if not isinstance(width, int) or width < 1:
        raise ValueError("Use a positive lensing width")
    n = len(jax.tree.leaves(inputs)[0])
    if n < width or n % width:
        raise ValueError("Lensing width must divide the physical batch")
    if n == width:
        return fn(inputs)

    def take(x):
        if len(x) != n:
            raise ValueError("Mixed batch sizes in the physical history")
        return x.reshape(n // width, width, *x.shape[1:])

    y = jax.lax.map(fn, jax.tree.map(take, inputs))
    return y.reshape(n, *y.shape[2:])


def build(
    ss,
    method,
    dual,
    *,
    launcher=None,
    sweep_launcher=limber_sweep.make_call,
    nodes=False,
    sweep_width=None,
    residual=False,
):
    """Keep physical tangents grouped across the interpolation/lensing boundary."""
    if residual and (dual or method != "offset"):
        raise ValueError("The fused residual uses the batched value-only offset method")
    if method not in ANGLE_MAPS:
        raise ValueError("Unknown full-angle method")
    if sweep_width is not None and (
        dual or method not in BATCHED_ANGLES or type(sweep_width) is not int or sweep_width < 1
    ):
        raise ValueError("Separate sweep batching requires a batched value kernel")
    nout = len(ss.ells)
    sweep = None
    if method in COMPACT_ANGLES:
        sweep = sweep_launcher(5 if dual else 1)
    binding = None
    if method in ("fused", "combined", *BATCHED_ANGLES):
        if method in BATCHED_ANGLES and launcher is None:
            from . import angular_batch

            # Both correlation paths construct the contiguous ell=2,... table
            # from the length of the potential, as required by the recurrence.
            binding = angular_batch.launcher(
                7 if dual else 1,
                fold=2,
                attenuation="residual" if residual else BATCHED_ANGLES[method],
            )
        else:
            factory = angular_ffi.launcher if launcher is None else launcher
            binding = factory(7 if dual else 1)
    evaluate = (
        None if dual or binding is None else angular_ffi.differentiated(binding, residual=residual)
    )

    def project(context, primals, tangent):
        if (tangent is not None) != dual:
            raise ValueError("Missing or unexpected transfer tangents")
        geom, maps = context
        lens = lens_map.LinearLens(ss, maps)

        def powers(transfer, history, bg, params):
            # A tiled projection can integrate the primordial power before
            # leaving each tile. In that case the first argument is TT, TE, EE.
            raw = transfer if nodes else radial.node_spectra(ss, transfer, params)
            if raw.shape != (3, maps.multipoles.shape[1]):
                raise ValueError("Expected all three unlensed node spectra")
            smooth = jnp.matmul(raw, maps.multipoles.T, precision="highest")
            if sweep is not None:
                return smooth
            return smooth, lens_map.potential(lens, ss.lensing_ells, history, bg, params)

        base, tangent_sky = jvp_stage(jax.vmap(powers), primals, tangent)
        if sweep is None:
            (raw, pp), dots = base, tangent_sky
        else:
            _, pt, bg, params = primals
            seed = None
            if dual:
                _, dpt, dbg, dp = tangent
                # The final two primordial seeds must not move the matter history.
                dpt, dbg = jax.tree.map(lambda x: x[:4], (dpt, dbg))
                seed = dpt, dbg, dp
            raw = base
            if sweep_width is None:
                pp, dpp = limber_sweep.evaluate(ss, maps, pt, (bg, params), sweep, tangents=seed)
            else:
                # Keep the spline and matter histories in small tiles. Only the
                # angular powers need to coexist for the Wigner transforms.
                def potential(group):
                    history, b, p = group
                    return limber_sweep.evaluate(ss, maps, history, (b, p), sweep)[0]

                pp = chunks(potential, sweep_width, (pt, bg, params))
                dpp = None
            dots = None if tangent_sky is None else (tangent_sky, dpp)

        def sky(spectra):
            c = spectra[..., ss.ells - 2]
            return jnp.pad(c, [(0, 0)] * (c.ndim - 1) + [(2, 0)]) * (2.7255e6) ** 2

        if binding is not None and dual:
            if dots[0].shape != (6, *raw.shape) or dots[1].shape != (6, *pp.shape):
                raise ValueError("The joint CUDA path requires six physical directions")
            inputs = jax.tree.map(lambda v, d: jnp.concatenate((v[None], d)), (raw, pp), dots)

            def one_pair(r, p):
                return sky(angular_columns.apply(geom, r, p, nout, binding))

            result = jax.vmap(one_pair, in_axes=1, out_axes=1)(*inputs)
            return result[0], result[1:]

        def one(r, p):
            if method == "sweep":
                t, x, e, _, b = angular.correlate(geom, r, p, nout, response=dual)
            else:
                t, x, e, _, b = angular_blocks.correlate(
                    geom, r, p, nout, separate=method != "factored", response=dual, kernel=evaluate
                )
            return sky(jnp.stack((t, e, b, x)))

        return jvp_stage(jax.vmap(one), (raw, pp), dots)

    return project
