"""Value-only CPU producers with the same fixed helium model and physical reionization input."""

import equinox as eqx
from abcmb.model_helpers import _recomb_mapped
from abcmb.utils.batching import stack_batch
from boltzmann import physical, stages

from .cell_integrals import stages as cell_stages
from .saha import activate


OPACITY = dict(expansion="native", saha="panels", opacity="gauss", order=4, rsa="first-hit")


def species_scope(mode):
    """Normalize opt-in settings. Boolean True denotes the original all-species test."""
    if mode is True or mode == "all":
        return "all"
    if mode in ("hydrogen", "binary"):
        return mode
    if mode is False or mode is None:
        return None
    raise ValueError("Use HyRex defaults, all species, hydrogen or binary")


def endpoint_settings(*, opacity, thermal_lu, batch_width=None, thermal_rodas=False):
    """Keep physical opacity and local linear algebra as independent choices."""
    scope = species_scope(thermal_rodas)
    if scope and batch_width is None:
        raise ValueError("Rodas5P requires a batch width and parallel dense output")
    if batch_width is not None:
        if not (
            opacity
            and thermal_lu
            and type(batch_width) is int
            and batch_width >= 2
            and batch_width % 2 == 0
        ):
            raise ValueError("Require an even worker batch with Saha panels, opacity and LU")
        if thermal_rodas:
            description = {}
            if scope == "binary":
                from .thermal_clock import FRACTION_BITS

                description["step_fraction_bits"] = FRACTION_BITS
            return dict(
                OPACITY,
                **description,
                integrator={
                    "hydrogen": "hydrogen-rodas5p",
                    "binary": "binary-hydrogen-rodas5p",
                    "all": "rodas5p",
                }[scope],
                linear="inline-pivoted-lu",
                output="parallel-rodas5p",
                rows_per_worker=batch_width,
            )
        return dict(
            OPACITY,
            chord="inline-pivoted-lu",
            output="parallel-hermite",
            rows_per_worker=batch_width,
        )
    if not thermal_lu:
        return dict(OPACITY) if opacity else None
    stages = (
        OPACITY
        if opacity
        else dict(expansion="native", saha="serial", opacity="native", rsa="first-hit")
    )
    return dict(stages, chord="inline-pivoted-lu")


def producer(
    model,
    name,
    *,
    thermal_lu=False,
    parallel=False,
    parallel_saves=False,
    unroll_stages=False,
    thermal_rodas=False,
):
    """Keep the HyRex equations and optionally batch the independent adaptive loops."""
    if thermal_rodas and not (parallel and parallel_saves):
        raise ValueError("Use Rodas5P only on the parallel FP64 value path")
    if model.PE.jac_structure is not None or model.specs["bbn_type"].lower() != "":
        raise ValueError("Require a fixed-helium external perturbation model")
    if name not in ("native", "panels", "opacity", "cells"):
        raise ValueError("Unknown thermal method")
    if parallel:
        if name not in ("opacity", "cells"):
            raise ValueError("The parallel producer needs the batched panel and opacity stages")
        from abcmb.model_helpers import _recomb_vmapped as recombine
    else:
        recombine = _recomb_mapped
    if name != "native":
        model = activate(model)
    if unroll_stages:
        if not thermal_lu or name != "opacity" or parallel_saves:
            raise ValueError("Use local stages only for the opacity and thermal LU value case")
        from .thermal_stages import unroll

        model = unroll(model)
    elif parallel_saves:
        if not thermal_lu or name != "opacity":
            raise ValueError("Parallel HyRex output requires the opacity and thermal LU path")
        from .thermal_dense import parallel_output

        if thermal_rodas:
            from .thermal_rodas import HydrogenRodas, RodasChemistry

            if species_scope(thermal_rodas) == "binary":
                from .thermal_clock import ClockedChemistry as kind
            else:
                kind = HydrogenRodas if thermal_rodas == "hydrogen" else RodasChemistry
            model = parallel_output(model, chemistry=kind)
        else:
            model = parallel_output(model)
    elif thermal_lu:
        from .thermal_lu import inline_lu

        model = inline_lu(model)
    if name in ("native", "panels"):
        return stages(model, map_recombination=True, external_ode=True)[1][0]

    first, last = cell_stages(model, OPACITY["order"])
    if name == "opacity":
        # RSA reads the expansion clock and local Thomson time. Leave both
        # upstream of the new opacity accumulation with their original grid.
        first = model._get_BG_pre_recomb_vmapped

    @eqx.filter_jit
    def values(rows, diff):
        if diff or rows.ndim != 2 or rows.shape[-1] != 6:
            raise ValueError("Expected value-only physical inputs")
        params = stack_batch(
            [model.add_derived_parameters(physical(row)) for row in rows], shard=False
        )[0]
        pre = first(params)
        rec = recombine(model.RecModel, pre.recomb_inputs, params)
        bg = last(params, pre, rec)
        return (bg, params), None, None

    return values
