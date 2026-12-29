"""Check row order, identical data, and JIT boundaries for independent thermal work."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import host_pairs
from .stream import paired_background


def native(x, dual):
    return x**2, 2 * x if dual else None, x[:, 2].astype(jnp.int32)


@pytest.mark.parametrize("dual", [True, False])
def test_independent_pairs_in_and_out_of_callback(dual):
    x = np.arange(8 * 6, dtype=np.float64).reshape(8, 6)
    (a, unpack), layout = paired_background(native, x, dual=dual, split=True)
    (b, _), info = paired_background(native, x, dual=dual, split=True, workers=2)
    assert layout == info
    report = host_pairs.compare(a, b, np.stack([x, x[::-1]]))
    assert report["identical"]
    call, _ = paired_background(native, x, dual=dual, workers=2)
    left = unpack(a(x))
    right = jax.jit(call)(jnp.asarray(x))
    for expected, actual in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(np.asarray(right[0]).reshape(8, 6), x**2)


def test_no_ignored_worker_or_changed_position():
    x = np.arange(4 * 6, dtype=np.float64).reshape(4, 6)
    with pytest.raises(ValueError):
        paired_background(native, x, workers=0)
    with pytest.raises(ArithmeticError):
        host_pairs.compare(lambda x: (x,), lambda x: (x[::-1],), [x])
