"""Full-resolution lensed ABCMB spectra and six simultaneous cosmological tangents."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from abcmb import species
from abcmb.main import Model
from abcmb.utils.batching import (
    equal_chunk, jvp_stage_chunked, pad_directions, stack_batch, xla_safe_chunk,
)

from sample import params


def physical(row):
    p = params(row)
    p["N_nu_massive"] = 1.0
    return p


def prepare(rows, coarse=False, implicit_jvp=False, indexed_saves=False,
            grid="dense", row_major=False, node_design=None, compact_history=False,
            linear_precision="fp64", *, external_ode=False):
    opts = dict(l_max=2508, k_max=0.5)
    if coarse:
        opts = dict(l_max=64, k_max=0.05, k_step_super=0.035, k_step_sub=0.38)
    if node_design is not None:
        if grid != "sparse":
            raise ValueError("Custom nodes require a sparse grid")
        opts["ksets"] = str(node_design)
    if compact_history:
        opts["compact_history"] = True
    if implicit_jvp:
        opts["implicit_jvp"] = implicit_jvp
    if indexed_saves:
        opts["indexed_saves"] = True
    m = Model(
        user_species=(species.MassiveNeutrino,),
        lensing=True,
        rsa=True,
        input_tau_reion=True,
        nonlinear="",
        bbn_type="",
        k_pivot=0.05,
        k_grid=grid,
        row_major=row_major,
        map_chunks=True,
        hierarchy_schur=True,
        linear_precision=linear_precision,
        differentiate_transfer_start=True,
        **opts,
    )
    if not external_ode:
        m = m.prepare_jit([physical(row) for row in rows])
    elif m.PE.jac_structure is not None:
        raise ValueError("Expected an unprobed perturbation model for external integration")
    assert m.PE.specs.get("implicit_jvp", False) == implicit_jvp
    assert m.PE.specs.get("indexed_saves", False) == indexed_saves
    assert set(m.SS.spectrum_only_params) == {"A_s", "n_s"}
    assert m.PE.specs["k_grid"] == grid
    assert m.PE.specs["linear_precision"] == linear_precision
    if not coarse and grid == "dense":
        assert len(m.PE.k_axis_perturbations) == 601
    if grid == "sparse":
        assert m.SS.ksets is not None and m.SS.k_node_matrix.shape[1] == m.SS.n_k_cmb
    return m


def host_background(background, destination):
    """Wrap a compiled background stage across explicit device boundaries.

    The stage propagates its own forward directions on CPU. Call this
    wrapper from Python between compiled stages, outside an enclosing jit.
    """
    cpu = jax.devices("cpu")[0]

    def on_host(rows, diff):
        with jax.default_device(cpu):
            result = background(jax.device_put(rows, cpu), diff)
        if any(t.devices() != {cpu} for t in jax.tree.leaves(result) if eqx.is_array(t)):
            raise RuntimeError("The background stage did not complete on CPU")
        return jax.device_put(result, destination)

    return on_host


def stages(m, chunk=101, skip=True, *, map_recombination=False, late_tau=False, integral_order=0,
           external_ode=False, parallel_phases=False):
    if parallel_phases and not (external_ode and late_tau):
        raise ValueError("Parallel thermal phases require the delayed external response")
    placement = {}
    if external_ode:
        # This producer is called with pairs on CPU0. Avoid any transfer back
        # to the default accelerator inside get_BG_batched. The two identity
        # maps preserve both axes and the original HyRex loop per cosmology.
        if (m.PE.jac_structure is not None or not map_recombination
                or m.specs["bbn_type"].lower() != ""):
            raise ValueError("Use the external producer with this fixed-helium host model only")
        placement = dict(shardfn=lambda tree: tree, dir_shardfn=lambda tree: tree)
    if integral_order and not late_tau:
        raise ValueError("Cell quadratures are only available for delayed thermal directions")
    if late_tau and not (skip and map_recombination):
        raise ValueError("The delayed optical-depth seed requires the mapped four-direction path")
    active = np.array([True] * 4 + [False] * 2) if skip else np.ones(6, dtype=bool)

    def derived(rows):
        return stack_batch([m.add_derived_parameters(physical(row)) for row in rows], shard=False)[
            0
        ]

    @eqx.filter_jit
    def background(rows, diff, *, tau_only=False):
        if tau_only and not (late_tau and diff):
            raise ValueError("The optical-depth proposal requires delayed physical derivatives")
        if diff:
            directions = jnp.broadcast_to(jnp.eye(6)[:, None, :], (6, len(rows), 6))
            p, dp = jax.vmap(lambda d: jax.jvp(derived, (rows,), (d,)), out_axes=(None, 0))(
                directions
            )
            short = jax.tree.map(lambda t: t[: active.sum()], dp)
            if late_tau:
                from modax_pe.thermal import delayed

                bg, dbg = delayed(m, p, short, integral_order=integral_order, tau_only=tau_only,
                                  parallel=parallel_phases)
                if tau_only:
                    return (bg, p), (dbg, jax.tree.map(lambda t: t[3:], short)), jax.tree.map(
                        lambda t: t[3:], dp
                    )
            else:
                bg, dbg = m.get_BG_batched(p, short, map_recombination=map_recombination, **placement)
            return (bg, p), (dbg, short), dp
        p = derived(rows)
        bg, _ = m.get_BG_batched(p, map_recombination=map_recombination, **placement)
        return (bg, p), None, None

    @eqx.filter_jit
    def evolve(z, dz):
        if external_ode:
            raise ValueError("Native Kvaerno5 needs a prepared model")
        out = m.PE.full_evolution_batched(z, k_chunk_size=chunk, args_dot=dz)
        if dz is None:
            return out, None
        return out

    @eqx.filter_jit
    def project(z, dz, dp, pt, dpt, angular=None):
        tangent = (
            None if dz is None else (pad_directions(dpt, active), pad_directions(dz[0], active), dp)
        )
        # The physical inputs have six directions but only four enter evolution.
        # Apply the upstream spectrum memory and XLA indexing guards after padding.
        n = jax.tree.leaves(z[1])[0].shape[0]
        directions = 1 if tangent is None else 6
        points = max((m.specs["n_lna_PE"] - 1) * m.SS.k_axis_transfer.shape[0],
                     m.SS.n_lna_lensing * (m.SS.l_top - 1))
        limit = xla_safe_chunk(32 if tangent is None else 4, directions * points)
        if angular is None:
            aggregate = m._cls_vmapped
        else:
            from research.planck.hmc.projection.angular import from_native

            def one(table, bg, params):
                return from_native(m.SS, angular, table, bg, params)
            aggregate = jax.vmap(one)
        cl, dc = jvp_stage_chunked(aggregate, (pt, *z), tangent, equal_chunk(n, limit))

        def pack(cls):
            x = jnp.stack([cls[i] for i in (0, 2, 4, 1)], axis=-2)
            return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(2, 0)]) * (2.7255e6) ** 2

        return pack(cl), None if dc is None else pack(dc)

    def theory(rows, diff=True):
        z, dz, dp = background(rows, diff)
        pt, dpt = evolve(z, dz)
        return project(z, dz, dp, pt, dpt)

    return theory, (background, evolve, project)
