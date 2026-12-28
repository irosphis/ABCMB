"""Validate the same BlackJAX update on a discontinuous target with known moments."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.mcmc import integrators as bi
from blackjax.mcmc.hmc import flip_momentum
from diagnostics import stats
from dynamics import coordinates, integrator, refresh, trajectory, transition

from target import COSMO


def run(interior=False):
    # First check the split integrator against BlackJAX's own velocity Verlet.
    q = jnp.array([[-0.6, 0.4], [0.3, -1.8]])
    grad = -q
    p = -0.5 * (q * q).sum(-1)
    _, _, s = refresh(jax.random.PRNGKey(32), q, p, grad)
    ref = bi.velocity_verlet(lambda x: -0.5 * x @ x, lambda v: 0.5 * v @ v)
    ref1 = jax.vmap(ref, in_axes=(0, None))(s, 0.4)
    normal = integrator(lambda z: (-0.5 * (z * z).sum(-1), -z))
    for x, y in zip(normal(s, 0.4), ref1):
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-12)

    # Use an intentionally non-conservative, position-only force. The exact
    # acceptance step includes the discontinuous target at both endpoints.
    def vf(z):
        f = -z.at[:, 0].add(0.14 * z[:, 1])
        return -0.5 * (z * z).sum(-1) + jnp.where(z[:, 0] >= 0, jnp.log(4.0), 0.0), f

    step = integrator(vf)
    # The interior energy is deliberately unrelated to the target. The
    # momentum kicks still use a deterministic function of position.
    alternate = None
    if interior:
        alternate = integrator(lambda z: (500. * (z * z).sum(-1), -0.91 * z))

    end = trajectory(step, bi.IntegratorState(q, s.momentum, *vf(q)), 0.41, 4, alternate)
    density, force = vf(end.position)
    np.testing.assert_array_equal(end.logdensity, density)
    np.testing.assert_array_equal(end.logdensity_grad, force)

    def prop(x):
        z, v = x[:2][None, :], x[2:][None, :]
        t = bi.IntegratorState(z, v, *vf(z))
        t = trajectory(step, t, 0.41, 4, alternate)
        t = flip_momentum(t)
        return jnp.concatenate([t.position[0], t.momentum[0]])

    x = jnp.array([0.5, -0.8, 0.9, 1.2])
    rev = float(jnp.max(jnp.abs(prop(prop(x)) - x)))
    det = float(jnp.linalg.det(jax.jacfwd(prop)(x)))
    assert rev < 1e-12 and abs(abs(det) - 1) < 1e-12

    @jax.jit
    def sample(z, key):
        def iteration(st, _):
            t, k, info = transition(step, st[0], st[1], 0.41, 4, interior_step=alternate)
            return (t, k), (t[0], info["accept"])

        return jax.lax.scan(iteration, ((z, *vf(z)), key), None, length=12288)[1]

    samples, acc = sample(jnp.zeros((8, 2)), jax.random.PRNGKey(240))
    samples = np.asarray(samples[2048:])
    a, b = samples[:, :, 0], samples[:, :, 1]
    obs = np.array([(a >= 0).mean(), a.mean(), (a * a).mean(), b.mean(), (b * b).mean()])
    exact = np.array([0.8, 0.6 * np.sqrt(2 / np.pi), 1.0, 0.0, 1.0])
    np.testing.assert_allclose(obs, exact, atol=0.035, rtol=0.0)
    return dict(
        observed=obs.tolist(),
        expected=exact.tolist(),
        accept=float(acc[2048:].mean()),
        reversal=rev,
        determinant=det,
        chains=8,
        retained=len(a),
        first_param_diagnostics=list(map(float, stats(a))),
    )


def check_coordinates(spec):
    names = COSMO + [name for name, d in spec.items() if "prior" in d]
    center, scale = [], []
    for name in names[6:]:
        p = spec[name]["prior"]
        center.append(p["loc"] if "loc" in p else (p["min"] + p["max"]) / 2.0)
        scale.append(0.4 * spec[name]["proposal"])
    from target import CENTER, COSMO_SCALE

    encode, decode = coordinates(names, np.r_[CENTER, center], np.r_[COSMO_SCALE, scale], spec)
    q = jnp.linspace(-0.8, 0.8, len(names))
    x, ld, dx, dld = decode(q)
    np.testing.assert_allclose(encode(x), q, atol=2e-11)
    jac = jax.jacfwd(lambda v: decode(v)[0])(q)
    np.testing.assert_allclose(np.diag(jac), dx, rtol=1e-11)
    np.testing.assert_allclose(jnp.linalg.slogdet(jac)[1], ld, rtol=1e-11)
    np.testing.assert_allclose(jax.grad(lambda v: decode(v)[1])(q), dld, atol=1e-11)


if __name__ == "__main__":
    check_coordinates(
        json.loads(Path(__file__).resolve().parents[1].joinpath("nuisance.json").read_text())
    )
    for name, interior in [("kernel", False), ("interior", True)]:
        result = run(interior)
        print(name, result)
        Path(name + ".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
