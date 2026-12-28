"""Exercise grouping and scheduling without a CUDA device or Planck archive."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.planck.hmc.forward.pipeline import evaluate, schedule


def test_background_lookahead():
    ready = Event()
    seen = []

    def prepare(i):
        seen.append(i)
        if i == 2:
            ready.set()
        return i

    def finish(i):
        if i == 1:
            assert ready.wait(timeout=5.)
            assert seen == [1, 2]
        return 7*i

    with ThreadPoolExecutor(max_workers=1) as worker:
        assert schedule([1, 2, 3], prepare, finish, worker) == [7, 14, 21]

        def fail_on_second(i):
            if i == 2:
                raise ArithmeticError("Invalid background")
            return i

        with pytest.raises(ArithmeticError, match="Invalid background"):
            schedule([1, 2, 3], fail_on_second, lambda i: i, worker)


def test_grouped_cpu_contract():
    cpu = jax.devices("cpu")[0]

    def prepare(rows, diff):
        assert not diff and rows.devices() == {cpu}
        return rows*3, None, None

    def evolve(z, _):
        status = jnp.tile(jnp.asarray([0, 52, 3, 20]), (len(z), 2, 1))
        return z+1, None, status

    def project(table, z, dz, dp, p, tangent, angular):
        return 2*p+z, None

    def score(x, c):
        return c[:, :4]+x[:, 6:10]

    model = SimpleNamespace(gpu=cpu, stages={False: (evolve, project)}, samples=20,
                            table=None, angular=None, background=prepare)
    with jax.default_device(cpu), ThreadPoolExecutor(max_workers=1) as worker:
        x = jnp.arange(4*27, dtype=float).reshape(4, 27)
        expected = x[:, :6]*9+2
        for width in (1, 2, 4):
            c, parts, status, times = evaluate(model, x, score, width, worker)
            np.testing.assert_array_equal(c, expected)
            np.testing.assert_array_equal(parts, score(x, expected))
            assert status.shape == (4, 2, 4)
            assert len(times["background"]) == len(times["evolution_projection"]) == 4//width
        model.samples = 21
        with pytest.raises(ArithmeticError, match="Invalid perturbation"):
            evaluate(model, x, score, 2, worker)
