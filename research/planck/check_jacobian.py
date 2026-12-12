"""Validate the v1.0.0 stage Jacobian on real scalar RHSs, before & after RSA."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from abcmb import species
from abcmb.main import Model
from abcmb.utils.fixediter_kvaerno5 import (
    coloring,
    compressed_jacobian,
    structured_inverse,
)


def model(mode, **kwargs):
    return Model(
        user_species=(species.MassiveNeutrino,),
        l_max=2508,
        k_max=0.5,
        input_tau_reion=True,
        rsa=True,
        bbn_type="",
        k_pivot=0.05,
        nonlinear="",
        lensing=True,
        compress_jacobian=(mode == "compressed"),
        **kwargs,
    )


def main():
    m = model("compressed")
    pe = m.PE
    n = 1 + sum(int(sp.num_equations) for sp in m.species_list)
    tails = pe.jac_tails
    colors, mask = coloring(n, tails)
    assert (n, int(max(colors) + 1)) == (103, 28) and len(tails) == 6
    assert all((mask[:, colors == color].sum(axis=1) <= 1).all() for color in np.unique(colors))
    assert not model("full").PE.jac_tails
    print("dimensions", n, max(colors) + 1, tails, flush=True)
    points = [
        dict(Neff=3.046, YHe=0.2454006, N_nu_massive=1.0, h=h, omega_b=b, omega_cdm=c)
        for h, b, c in ((0.674, 0.02237, 0.12), (0.657, 0.02195, 0.123))
    ]
    pstack = jax.tree.map(lambda *xs: jnp.stack(xs), *map(m.add_derived_parameters, points))
    bgs, _ = m.get_BG_batched(pstack)
    probe = pe.probe_structure((bgs, pstack), batched=True)
    layout = probe.jac_structure
    print("hubs and blocks", len(layout[0]), len(layout[1]), flush=True)

    @jax.jit
    def check(bg, p, k, t, s):
        y = jnp.sin(jnp.arange(n) + t) * 1e-5

        def fun(z):
            return pe.get_derivatives(t, z, (k, bg, p, s))

        full = jax.jacfwd(fun)(y)
        grouped = compressed_jacobian(fun, y, tails)

        def inv(a):
            return structured_inverse(jnp.eye(n) - 0.01 * a, layout)

        delta = jnp.max(abs(grouped - full))
        ref = inv(full)
        return jnp.stack(
            [
                jnp.max(jnp.where(mask, 0.0, abs(full))),
                delta,
                delta / (1 + jnp.max(abs(full))),
                jnp.max(abs(ref - inv(grouped))) / (1 + jnp.max(abs(ref))),
            ]
        )

    rows = []
    for i in range(2):
        bg, p = jax.tree.map(lambda x: x[i], (bgs, pstack))
        for k in (0.0002, 0.01, 0.04, 0.12, 0.35, 1.5):
            sw = float(pe.get_rsa_switch(k, (bg, p)))
            for t in (
                (-9.0, -7.0, -5.0, -0.1, sw - 1.0e-6, sw + 1.0e-6)
                if sw < 0
                else (-9.0, -7.0, -5.0, -0.1)
            ):
                err = np.asarray(check(bg, p, k, t, sw))
                rows.append([i, k, t, sw, *err.tolist()])
    values = np.asarray(rows)[:, 4:]
    report = dict(
        device=str(jax.devices()[0]),
        dimension=n,
        directions=int(max(colors)) + 1,
        tails=tails,
        cases=len(rows),
        errors=["outside_mask", "max_abs_J", "scaled_J", "scaled_structured_inverse"],
        maxima=values.max(0).tolist(),
        row_prefix=["cosmology", "k", "lna", "rsa_switch"],
        rows=rows,
    )
    Path("jacobian_cpu.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(len(rows), report["maxima"], flush=True)
    assert np.isfinite(values).all() and values[:, 0].max() == 0 and values[:, 2:].max() < 1e-11


if __name__ == "__main__":
    main()
