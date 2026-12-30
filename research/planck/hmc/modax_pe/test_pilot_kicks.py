"""Check a nonconservative endpoint kick under the actual coordinate pullback."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc.integrators import IntegratorState

from .chain_groups import production_work
from .pilot_kicks import fixed_pullback, pilot_response, symmetric


@pytest.mark.parametrize("linear", [False, True])
def test_endpoint_volume_and_fresh_reverse(linear):
    origin = jnp.linspace(-0.2, 0.1, 11)[None]
    root = jnp.eye(11).at[9, 0].set(0.23)

    def physical(x):
        return x, -0.1 * jnp.sum(x**2, axis=1), None, None

    def score(x, c):
        y = c[:, 0, 0]
        return jnp.stack(
            (
                -0.5 * jnp.sum(x**2, axis=1),
                -0.4 * (y - x[:, 9]) ** 2,
                -1.1 * (y > 0.0),
                jnp.zeros_like(y),
            ),
            axis=-1,
        )

    kick = fixed_pullback(physical, score, center=jnp.zeros(6) if linear else None)
    # The model depends on x0 and x1. The response also kicks x3.
    columns = jnp.ones((6, 2, 1, 1)).at[3].set(-2.3)
    response = pilot_response(columns)
    if linear:
        response = jnp.zeros((7, *response.shape)).at[0].set(response)
        response = response.at[3, 0, 0, 0].set(0.63).at[1, 3, 0, 0].set(-0.75)

    def endpoint(q, b):
        c = (jnp.sin(q[:, 0]) - 0.35 * q[:, 1])[:, None, None]
        return (*kick(q, b, c, response), c)

    orbit = symmetric(origin, endpoint)

    def forward(qp):
        q, p = jnp.split(qp[None], 2, axis=-1)
        parts, ld, _, g, _ = endpoint(q, root)
        state = IntegratorState(q, p, parts.sum(-1) + ld, g)
        end, trace = orbit(state, 1.17, 1, root)
        assert trace["c"].shape == (1, 1, 1, 1)
        return jnp.concatenate((end.position, -end.momentum), axis=1)[0]

    probe = jnp.linspace(-0.42, 0.63, 22)
    z = probe[:11]
    grad = jax.jacfwd(lambda q: endpoint(q[None], root)[3][0])(z)
    assert abs(grad[0, 3] - grad[3, 0]) > 0.1
    actual = jax.jit(forward)(probe)
    np.testing.assert_allclose(forward(actual), probe, rtol=0.0, atol=3.0e-14)
    np.testing.assert_allclose(abs(jnp.linalg.det(jax.jacfwd(forward)(probe))), 1.0, rtol=1.0e-13)
    np.testing.assert_array_equal(actual[9:11], probe[9:11])
    with pytest.raises(ValueError):
        pilot_response(columns[:3])


def test_only_endpoint_consumes_thermal_calls():
    def calls(n, queued):
        return dict(calls=n, crossing=0, queued=queued, ready=queued, crossing_ready=0)

    host = [calls(16, 8), calls(0, 0)]
    report = dict(
        host_counters=host,
        series=[dict(host=host)],
        chain_groups=4,
        value_groups=2,
        block=8,
        steps=1,
        pilot_kicks=True,
    )
    stats = production_work(report)
    assert stats["endpoint"]["calls"] == 16 and not stats["force"]["calls"]
    host[1]["calls"] = 1
    with pytest.raises(ValueError):
        production_work(report)
