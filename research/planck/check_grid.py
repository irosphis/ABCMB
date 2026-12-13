"""Numerical check of a dynamic, staged JVP under an outer jit on CPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from abcmb import species
from abcmb.main import Model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--moving", action="store_true", help="Differentiate the uniform grid origin")
parser.add_argument("--schur", action="store_true", help="Use the compact multipole Schur factors")
parser.add_argument("--output", type=Path, required=True)
a = parser.parse_args()
a.output.mkdir(exist_ok=False, parents=True)
t0 = perf_counter()
model = Model(
    user_species=(species.MassiveNeutrino,),
    l_max=64,
    lensing=False,
    k_max=0.05,
    k_step_super=0.035,
    k_step_sub=0.38,
    input_tau_reion=True,
    rsa=True,
    differentiate_transfer_start=a.moving,
    hierarchy_schur=a.schur,
)
names = ["omega_b", "omega_cdm", "h", "tau_reion", "logAs", "n_s"]
x = jnp.array([0.02237, 0.120, 0.674, 0.0544, np.log(21.0), 0.9649])


def inputs(x):
    return dict(
        omega_b=x[0],
        omega_cdm=x[1],
        h=x[2],
        tau_reion=x[3],
        A_s=jnp.exp(x[4]) * 1e-10,
        n_s=x[5],
        Neff=3.046,
        N_nu_massive=1.0,
        m_nu_massive=0.06,
        YHe=0.2454006,
    )


m = model.prepare_jit([inputs(x), inputs(x.at[2].set(0.678))])


def derived(u):
    return m.add_derived_parameters(inputs(u))


@jax.jit
def evaluate(u, v):
    params, dots = jax.jvp(derived, (u,), (v,))
    out = m.run_parallel_cosmologies_jvp([params], [dots], shard=False)
    return (
        jnp.stack((out.ClTT, out.ClTE, out.ClEE))[:, 0, :],
        jnp.stack((out.ClTT_batched_dot, out.ClTE_batched_dot, out.ClEE_batched_dot))[:, 0, 0, :],
    )


print("prepared", len(m.PE.k_axis_perturbations), perf_counter() - t0)
report = dict(
    moving=a.moving,
    schur=a.schur,
    jax=jax.__version__,
    k=len(m.PE.k_axis_perturbations),
    ell_max=64,
    spectra=["TT", "TE", "EE"],
    parameters=names,
    comparisons={},
)
grad = []
central = []
for i, name in enumerate(names):
    u = jnp.eye(6)[i]
    primal, g = map(np.asarray, evaluate(x, u))
    if i == 0:
        ref = primal
    np.testing.assert_array_equal(primal, ref)
    assert np.isfinite(g).all() and np.max(abs(g)) > 0
    grad.append(g)
    print("jvp", name, perf_counter() - t0, evaluate._cache_size(), np.max(abs(g)))
    if name == "logAs":
        np.testing.assert_allclose(g, primal, rtol=1.0e-8, atol=1.0e-28)
grad = np.stack(grad)
np.savez(a.output / "jvp.npz", gradients=grad, x=x, primal=ref)


@jax.jit
def forward(u):
    out = m.run_parallel_cosmologies([inputs(u)], shard=False)
    return jnp.stack([out.ClTT, out.ClTE, out.ClEE])[:, 0, :]


def error(a, b):
    return (np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).tolist()


base = np.asarray(forward(x))
report["forward_vs_jvp_relative_l2"] = error(ref, base)
print("Forward/JVP", report["forward_vs_jvp_relative_l2"], perf_counter() - t0)
for i, (name, step) in enumerate(zip(names, [2e-5, 1e-4, 5e-4, 1e-4, 1e-4, 1e-4])):
    v = jnp.eye(6)[i]
    rows = []
    for dt in [step, step / 2]:
        right, left = map(np.asarray, [forward(x + v * dt), forward(x - v * dt)])
        fd = (right - left) / (2 * dt)
        central.append(fd)
        rows.append(dict(step=dt, relative_l2=error(grad[i], fd)))
    print(name, rows, perf_counter() - t0)
    report["comparisons"][name] = rows
    report["cache_entries"] = [evaluate._cache_size(), forward._cache_size()]
    (a.output / "cpu-grad.json").write_text(json.dumps(report, indent=2, allow_nan=False))
assert report["cache_entries"] == [1, 1]
np.savez(a.output / "central.npz", fd=np.stack(central).reshape(6, 2, 3, -1))
