"""Check inclusive first-event semantics in the post-Saha chemistry schedule."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .saha import prefix


def serial(start, xs, limit):
    def advance(s):
        j, _, x, t = s
        value = xs[j]
        return j + 1, abs(value) > limit, x.at[j].set(value), t.at[j].set(start + j * 0.25)

    empty = jnp.full_like(xs, jnp.inf)
    return jax.lax.while_loop(
        lambda s: (s[0] < len(xs)) & ~s[1], advance, (0, jnp.array(False), empty, empty)
    )[2:]


@pytest.mark.parametrize("event", [0, 3, 4, 5, 7, 8, 9, 10, None])
def test_first_hit(event):
    # Equality at the threshold must not stop a post-Saha correction.
    x = jnp.linspace(0.25, 0.5, 11)
    if event is not None:
        x = x.at[event].set(-0.7)

    def panel(start, ys):
        def point(t):
            index = jnp.rint((t - start) / 0.25).astype(int)
            return ys[index], jnp.zeros_like(t)

        return prefix(start, 0.25, len(ys), point, 0.5, width=4)

    args = (jnp.array(0.13), x)
    direction = (jnp.array(1.1), x**2)
    control = jax.jvp(lambda t, a: serial(t, a, 0.5), args, direction)
    tested = jax.jvp(jax.jit(panel), args, direction)
    for a, b in zip(jax.tree.leaves(tested), jax.tree.leaves(control), strict=True):
        np.testing.assert_array_equal(a, b)


def test_concurrent_events():
    def path(x):
        def point(t):
            return jnp.where(t > x, t * t, jnp.where(t == x, 1.0, 0.0)), 0.0

        return prefix(0.0, 1.0, 9, point, 0.5, width=4)

    rows = jnp.array([0, 4, 8, 9])
    values, times = jax.jit(jax.vmap(path))(rows)
    count = np.minimum(np.array(rows) + 1, 9)
    for arr in (values, times):
        np.testing.assert_array_equal(jnp.isfinite(arr).sum(1), count)
    np.testing.assert_array_equal(values[jnp.arange(3), rows[:3]], 1.0)


@pytest.mark.parametrize("n,w", [(0, 4), (4, 0), (-1, 4)])
def test_grid_errors(n, w):
    with pytest.raises(ValueError):
        prefix(0.0, 1.0, n, None, 0.1, width=w)
