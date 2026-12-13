"""Localize JVP vs central-difference disagreement by replacing one tangent at a time."""

import json
from pathlib import Path
from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from abcmb import species
from abcmb.main import Model
from abcmb.utils.batching import jvp_stage, stack_batch


def inputs(x):
    return dict(
        omega_b=x[0],
        omega_cdm=x[1],
        h=x[2],
        tau_reion=x[3],
        A_s=jnp.exp(x[4]) * 1.0e-10,
        n_s=x[5],
        Neff=3.046,
        N_nu_massive=1.0,
        m_nu_massive=0.06,
        YHe=0.2454006,
    )


@eqx.filter_jit
def secant(center, plus, minus, h):
    # The forward path casts recombination padding indices to floats.
    # Match the differentiable leaves of the JVP primal instead.
    def slope(c, a, b):
        if not eqx.is_inexact_array(c):
            return None
        val = jnp.where(a == b, 0.0, (a - b) / (2 * h))
        return val[None, ...]

    return jax.tree.map(slope, center, plus, minus)


def run(mode):
    t = perf_counter()
    model = Model(
        user_species=(species.MassiveNeutrino,),
        l_max=64,
        lensing=False,
        k_max=0.05,
        k_step_super=0.035,
        k_step_sub=0.38,
        input_tau_reion=True,
        rsa=True,
        hierarchy_schur=True,
        differentiate_transfer_start=True,
    )
    x = jnp.array([0.02237, 0.120, 0.674, 0.0544, np.log(21.0), 0.9649])
    m = model.prepare_jit([inputs(x), inputs(x.at[2].set(0.678))])
    print("prepared", perf_counter() - t)

    def derive(u):
        return m.add_derived_parameters(inputs(u))

    @eqx.filter_jit
    def bg(u, v=None):
        if v is None:
            params, _, shard, *_ = stack_batch([derive(u)], shard=False)
            return m.get_BG_batched(params, shardfn=shard)[0], params
        p, d = jax.jvp(derive, (u,), (v,))
        params, dots, shard, dshard, _ = stack_batch([p], [d], False)
        B, Bd = m.get_BG_batched(params, dots, shard, dshard)
        return (B, params), (Bd, dots)

    @eqx.filter_jit
    def transfer(z, zd=None):
        return m.PE.full_evolution_batched(z, args_dot=zd)

    @eqx.filter_jit
    def cls(q, d=None):
        y, dy = jvp_stage(m._cls_vmapped, q, d)
        if d is None:
            return jnp.stack(y)[:, 0, :]
        return jnp.stack(dy)[:, 0, 0, :]

    store = {}
    rows = []
    points = [("omega_b", 0, 2.0e-5), ("h", 2, 5.0e-4)]
    factors = (1.0, 0.5, 0.125, 0.03125)
    label = "attribution"
    if mode == "series":
        points = points[-1:]
        factors = factors[:2]
        label = "quadrupole"
    for name, idx, step in points:
        v = jnp.eye(6)[idx]
        z, z1 = bg(x, v)
        y, y1 = transfer(z, z1)
        q = (y, *z)
        ad = np.asarray(cls(q, (y1, *z1)))
        print(name, "AD", np.max(np.abs(ad)), perf_counter() - t)
        assert np.isfinite(ad).all()
        if mode == "direct":
            store[name] = ad
            store[name + "_primal"] = np.asarray(cls(q))
            np.savez("bessel-jvp.npz", **store)
            continue
        if mode == "series":
            store["primal"] = np.asarray(cls(q))
        for j, factor in enumerate(factors):
            h = step * factor
            zp, zm = bg(x + h * v), bg(x - h * v)
            z2 = secant(z, zp, zm, jnp.array(h))
            _, y2 = transfer(z, z2)
            via_b = np.asarray(cls(q, (y2, *z2)))
            yp, ym = transfer(zp), transfer(zm)
            y3 = secant(y, yp, ym, jnp.array(h))
            via_p = np.asarray(cls(q, (y3, *z2)))
            fd = np.asarray((cls((yp, *zp)) - cls((ym, *zm))) / (2 * h))
            series = np.stack([ad, via_b, via_p, fd])
            assert np.isfinite(series).all()
            store[f"{name}_{j}"] = series
            norm = np.linalg.norm(fd, axis=1)
            rel = lambda a: (np.linalg.norm(a, axis=-1) / norm).tolist()
            delta = np.diff(series, axis=0)
            np.testing.assert_allclose(delta.sum(axis=0), fd - ad, rtol=1e-9, atol=1e-28)
            row = dict(
                name=name,
                h=h,
                total=rel(fd - ad),
                background=rel(delta[0]),
                perturbations=rel(delta[1]),
                projection=rel(delta[2]),
            )
            rows.append(row)
            print(
                name,
                h,
                [
                    [round(100 * e, 5) for e in row[k]]
                    for k in ["total", "background", "perturbations", "projection"]
                ],
                perf_counter() - t,
            )
            np.savez(label + ".npz", **store)
            Path(label + ".json").write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")


def series_phi0(x):
    u = x * x
    return u * (1 / 15 + u * (-1 / 210 + u * (1 / 7560 - u / 498960)))


def install():
    # Restrict the test to the first interpolation interval of ell=2.
    from abcmb.utils import bessel

    old = bessel._phi_all

    def near_origin(x, ell, limits, columns):
        a, b, c = old(x, ell, limits, columns)
        width = (limits[1] - limits[0]) / (columns[0].size - 1)
        use = (ell == 2) & (x >= 0) & (x < width)
        return jnp.where(use, series_phi0(jnp.where(use, x, 0.0)), a), b, c

    bessel._phi_all = near_origin


if __name__ == "__main__":
    import argparse
    import inspect

    from abcmb.utils import bessel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radial", choices=["default", "direct", "series"], default="default")
    mode = parser.parse_args().radial
    if mode == "direct":
        wrapped = bessel._phi_all
        bessel._phi_all = inspect.unwrap(wrapped)
        assert bessel._phi_all is not wrapped
    if mode == "series":
        install()
    run(mode)
