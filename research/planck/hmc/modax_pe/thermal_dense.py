"""Separate the HyRex adaptive integrator from its thousands of requested output times.

The four pinned HyRex methods decide the events, tolerances and save grids.
Kvaerno3 remains the default. Only the local binding of diffeqsolve changes. The installed modules
and other model instances retain their native behavior.
"""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from types import FunctionType, SimpleNamespace

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
from hyrex import helium, hydrogen

from .saha import Helium, AtomicHydrogen
from .thermal_lu import _HeliumSolve, _LateSolve, LocalChemistry


def ownership(times, ends):
    """Map uniform output times to the first accepted step ending at or after each time.

    A step ending at b advances the interpolation interval starting at
    upper_bound(times, b). Multiple short steps can share this index.
    The largest update wins. Use comparisons against the actual floating
    point knots on both sides of the candidate, including equality.
    """
    n = len(times)
    if n < 2 or times.ndim != 1 or ends.ndim != 1 or times.dtype != jnp.float64:
        raise ValueError("Require a vector of uniform FP64 save times")
    # Only the two linspace schedules in pinned HyRex call this helper.
    position = (ends - times[0]) * ((n - 1) / (times[-1] - times[0]))
    i = jnp.clip(position, 0, n - 1).astype(jnp.int32)
    j = i + (ends >= times[i]).astype(i.dtype)
    j += ((j < n) & (ends >= times[jnp.minimum(j, n - 1)])).astype(i.dtype)
    # A knot before times[0] maps to slot zero. The remaining knots are
    # padded with +inf and map to the discard slot after the output.
    index = (
        jnp.zeros(n, jnp.int32).at[j].max(jnp.arange(1, len(ends) + 1, dtype=i.dtype), mode="drop")
    )
    return jax.lax.cummax(index)


def sample(interp, times):
    """Evaluate the selected solver interpolant at the HyRex times."""
    end = interp.ts_size - 1
    active = (times <= interp.ts[end]) & (end > 0)
    starts = ownership(times, interp.ts[1:])
    indices = jnp.where(active, starts, 0)
    t = jnp.where(active, times, interp.ts[0])

    def pick(i, t):
        payload = jax.tree.map(lambda x: x[i], interp.infos)
        return interp.interpolation_cls(t0=interp.ts[i], t1=interp.ts[i + 1], **payload).evaluate(t)

    y = jax.vmap(pick)(indices, t)
    live = active.reshape((-1,) + (1,) * (y.ndim - 1))
    return SimpleNamespace(ts=jnp.where(active, times, jnp.inf), ys=jnp.where(live, y, jnp.inf))


def solve(term, solver, *, saveat, replacement=None, **kwargs):
    sub = saveat.subs
    if (
        type(solver) is not dfx.Kvaerno3
        or saveat.dense
        or not isinstance(sub, dfx.SubSaveAt)
        or sub.ts is None
        or sub.t0
        or sub.t1
        or sub.steps
        or sub.fn is not dfx.SubSaveAt(t1=True).fn
    ):
        raise ValueError("Require the HyRex Kvaerno3 output schedule")
    if replacement is not None:
        solver = replacement
    result = dfx.diffeqsolve(term, solver, saveat=dfx.SaveAt(dense=True), **kwargs)
    return sample(result.interpolation, sub.ts)


def bind(fn, solve_fn=solve):
    """Rebind a pinned, closure-free phase in a private namespace."""
    if (
        not isinstance(fn, FunctionType)
        or fn.__closure__
        or fn.__globals__.get("diffeqsolve") is not dfx.diffeqsolve
    ):
        raise ValueError("Unsupported HyRex solver binding")
    return FunctionType(
        fn.__code__, dict(fn.__globals__, diffeqsolve=solve_fn), fn.__name__, fn.__defaults__
    )


class _ParallelHelium(Helium):
    solve_HeII_full = bind(helium.helium_model.solve_HeII_full)


class _ParallelHydrogen(AtomicHydrogen):
    solve_emla_twophoton = bind(hydrogen.hydrogen_model.solve_emla_twophoton)
    solve_emla = bind(hydrogen.hydrogen_model.solve_emla)
    solve_TLA = bind(hydrogen.hydrogen_model.solve_TLA)


class _He(_HeliumSolve, _ParallelHelium):
    pass


class _H(_LateSolve, _ParallelHydrogen):
    pass


class ParallelOutput(LocalChemistry):
    def species(self):
        if not self.panels:
            raise ValueError("Require the panel prefix")
        return _He, _H


def parallel_output(model, *, chemistry=ParallelOutput):
    """Pair the panel prefix and pivoted linear solve with parallel dense output."""
    hashes = (
        (helium, "d81523097beef833aba972585a9ad744bb5eea3fd8c61b1b01520bbefa8f66f7"),
        (hydrogen, "722f143a6183efeaa67a29b823a09b2bbb3059e90d860f4c115bce8cfe1c7c44"),
    )
    if version("hyrexy") != "0.2.0" or any(
        sha256(Path(module.__file__).read_bytes()).hexdigest() != digest
        for module, digest in hashes
    ):
        raise ValueError("Use the pinned HyRex FP64 event and linspace schedules")
    return eqx.tree_at(lambda m: m.RecModel, model, chemistry(model.RecModel))
