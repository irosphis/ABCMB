"""Independent row contractions, including the two primordial-only seeds."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import compact_response, adjoint_sky


def test_forward_and_transpose():
    rng = np.random.default_rng(8817)

    def sample(*shape):
        return jnp.asarray(rng.normal(size=shape), jnp.float64)

    with jax.enable_x64():
        args = (sample(3, 5), sample(3), sample(3, 5), sample(3), sample(3))

        def sky(f, s, pp, a, n):
            y = f * s[:, None] + pp * jnp.exp(n[:, None])
            return y[:, None, :] * a[:, None, None]

        dots = tuple(sample(d, *x.shape) for d, x in zip((4, 4, 6, 6, 6), args, strict=True))
        x = sample(3, 27)

        def score(r, c):
            return c.sum(axis=(1, 2)), 2 * r, 2 * c

        raw, deriv = compact_response.columns(sky, args, dots)
        sky2, terms, g = adjoint_sky.projected_force(sky, score, x, args, dots)
        np.testing.assert_allclose(raw, sky2, atol=1.0e-13)
        np.testing.assert_allclose(terms, raw.sum(axis=(1, 2)), rtol=1.0e-13)
        expected = (2 * x).at[:, :6].add(2 * jnp.einsum("dbij,bij->bd", deriv, raw))
        np.testing.assert_allclose(expected, g, rtol=1.0e-13, atol=1.0e-13)
        for i in range(6):

            def varied(step):
                vals = [
                    v + step * t[i] if i < len(t) else v for v, t in zip(args, dots, strict=True)
                ]
                return jnp.sum(sky(*vals) ** 2, axis=(1, 2))

            fd = (varied(1.0e-5) - varied(-1.0e-5)) / 2.0e-5
            np.testing.assert_allclose(fd, g[:, i] - 2 * x[:, i], rtol=1.0e-7, atol=1.0e-8)
        with pytest.raises(ValueError):
            compact_response.columns(sky, args, (*dots[:-1], dots[-1][:-1]))
