"""Inspect the union of the perturbation Jacobian at multiple physical regimes."""

import jax
import jax.numpy as jnp
import numpy as np
from abcmb import species
from abcmb.main import Model
from abcmb.utils.batching import stack_batch
from abcmb.utils.fixediter_kvaerno5 import multipole_tails

from sample import params


def run():
    m = Model(
        user_species=(species.MassiveNeutrino,),
        lensing=True,
        l_max=2508,
        k_max=0.5,
        input_tau_reion=True,
        rsa=True,
        bbn_type="",
        nonlinear="",
    )
    pts = jnp.asarray(
        [
            [0.0223475, 0.1198425, 0.673505, 0.05332, np.log(21.0) - 0.00216, 0.96436],
            [0.0223925, 0.1201575, 0.674495, 0.05548, np.log(21.0) + 0.00216, 0.96544],
        ]
    )
    p, *_ = stack_batch([m.add_derived_parameters(params(q)) for q in pts], shard=False)
    bg, _ = m.get_BG_batched(p)
    J = np.asarray(m.PE.jacobian_pattern((bg, p), True))
    tails = multipole_tails(m.species_list)
    n = len(J)
    core = np.delete(np.arange(n), np.concatenate([np.arange(a, b) for a, b in tails]))
    print("core", core, "tails", tails)
    for a, b in tails:
        idx = np.delete(np.arange(n), np.arange(a, b))
        i, j = np.nonzero(J[a:b, idx])
        w, z = np.nonzero(J[idx, a:b])
        print(
            a,
            b,
            "V",
            list(zip((i + a).tolist(), idx[j].tolist())),
            "U",
            list(zip(idx[w].tolist(), (z + a).tolist())),
        )
    times = jnp.array([-11.0, -8.0, -7.1, -6.5, -6.0, -4.0, -0.05])
    ks = m.PE.k_axis_perturbations[::60]

    def matrices(t, k, b, pi):
        rsa = m.PE.get_rsa_switch(k, (b, pi))
        fun = lambda y: m.PE.get_derivatives(t, y, (k, b, pi, rsa))
        return jax.jacfwd(fun)(jnp.zeros(n))

    f = jax.jit(
        jax.vmap(
            jax.vmap(jax.vmap(matrices, in_axes=(None, None, 0, 0)), in_axes=(None, 0, None, None)),
            in_axes=(0, None, None, None),
        )
    )
    samples = np.asarray(f(times, ks, bg, p))
    assert np.all(np.isfinite(samples))
    np.savez("layout.npz", pattern=J, ks=ks, times=times, core=core, tails=tails, jac=samples)
    print("J", samples.shape, "nonzero", J.sum(), "max missed", np.abs(samples[..., ~J]).max())


if __name__ == "__main__":
    run()
