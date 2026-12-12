"""Fixed-metric nuisance proposals for the pinned Planck 2018 likelihood."""

import clipy
import jax
import jax.numpy as jnp
import numpy as np

from target import FILES


def metric(data, names, schema, x0, spectra):
    """Build once at a fixed anchor. Use only Plik and prior widths for the proposal."""
    plik = clipy.clik(str(next(data.rglob(FILES[0][1]))))
    lkl = plik._internal
    assert not plik._prior and not plik.rename_dict
    ps = jnp.concatenate(
        [spectra[i, : int(ell) + 1] for i, ell in enumerate(plik.get_lmax()) if ell >= 0]
    )
    nu = names[6:]

    def prediction(p):
        v = jnp.stack(
            [
                p[nu.index(name)] if name in nu else jnp.asarray(schema[name]["value"])
                for name in plik.get_extra_parameter_names()
            ]
        )
        cls, n = plik.normalize(jnp.concatenate([ps, v]))
        n = n | plik._default
        m = lkl.get_model_rq(lkl._calib(cls, n), n, bin=lkl.bins is not None)
        return m.ravel()[lkl.oo]

    x = jnp.array(x0[6:])
    d = lkl.rqh_f - prediction(x)
    # Check the internal data vector against the public packed-vector likelihood.
    p = jnp.stack(
        [
            x[nu.index(k)] if k in nu else jnp.asarray(schema[k]["value"])
            for k in plik.get_extra_parameter_names()
        ]
    )
    np.testing.assert_allclose(
        -0.5 * d @ (lkl.siginv @ d), plik(jnp.concatenate([ps, p])), rtol=1e-11
    )
    J = jax.jit(jax.jacfwd(prediction))(x)
    assert np.isfinite(np.asarray(J)).all()
    sigmas = []
    for k in nu:
        a = schema[k]["prior"]
        sigmas.append(
            a["scale"] if a.get("dist") == "norm" else (a["max"] - a["min"]) / np.sqrt(12)
        )
    # Regularize uniform directions by inverse box variance ONLY in the proposal.
    q = np.zeros(len(nu))
    q[nu.index("ksz_norm")] = 1.0 / 3
    q[nu.index("A_sz")] = 1.6 / 3
    F = np.asarray(J.T @ (lkl.siginv @ J)) + np.diag(np.asarray(sigmas) ** -2) + np.outer(q, q)
    F = (F + F.T) / 2
    L = np.linalg.cholesky(F)
    W = np.linalg.solve(L.T, np.eye(len(nu)))
    np.testing.assert_allclose(W.T @ F @ W, np.eye(len(nu)), rtol=1e-9, atol=1e-9)
    return F, W
