"""Value-only CPU producers with the same fixed helium model and physical reionization input."""

import equinox as eqx
from abcmb.model_helpers import _recomb_mapped
from abcmb.utils.batching import stack_batch
from boltzmann import physical, stages

from .cell_integrals import stages as cell_stages
from .saha import activate


OPACITY = dict(expansion="native", saha="panels", opacity="gauss", order=4, rsa="first-hit")


def endpoint_settings(*, opacity, thermal_lu):
    """Keep physical opacity and local linear algebra as independent choices."""
    if not thermal_lu:
        return dict(OPACITY) if opacity else None
    stages = (
        OPACITY
        if opacity
        else dict(expansion="native", saha="serial", opacity="native", rsa="first-hit")
    )
    return dict(stages, chord="inline-pivoted-lu")


def producer(model, name, *, thermal_lu=False, parallel=False):
    """Keep the HyRex equations and optionally batch the independent adaptive loops."""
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
    if thermal_lu:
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
