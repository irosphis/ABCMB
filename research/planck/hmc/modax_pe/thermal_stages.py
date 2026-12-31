"""Specialize Kvaerno3's four Runge--Kutta stages for HyRex's very small ODEs.

Keep Diffrax's tableau, adaptive controller, interpolation and events.
Optimistix still evaluates the VeryChord iteration and its implicit derivative.
"""

import diffrax as dfx
from diffrax._solution import update_result, is_okay
from diffrax._solver.base import vector_tree_dot
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import optimistix as optx

from .saha import Helium, AtomicHydrogen
from .thermal_lu import LocalChemistry, ThermalLU


def residual(slope, ctx):
    term, now, base, args, step, gamma = ctx
    return slope - term.vf(now, base + gamma * term.prod(slope, step), args)


class ThermalStages(dfx.Kvaerno3):
    """Single ODETerm, real scalar or a vector with one or two entries."""

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        if y0.dtype != jnp.float64 or y0.shape not in ((), (1,), (2,)) or solver_state is None:
            raise ValueError("Expected a scalar or a two-coordinate FP64 HyRex solve")
        first, saved = solver_state
        # The diagonal of stage one is zero. Its slope is explicit,
        # including at the first invocation of the adaptive loop.
        slope = jax.lax.cond(
            eqxi.unvmap_any(first | made_jump), lambda: terms.vf(t0, y0, args), lambda: saved
        )
        step = terms.contr(t0, t1)
        tableau = self.tableau
        fs = jnp.zeros((4, *y0.shape), y0.dtype).at[0].set(slope)
        status = dfx.RESULTS.successful
        # Every implicit stage uses the same linearization at the
        # predictor of stage two, the same as Diffrax AbstractESDIRK.
        for i in range(1, 4):

            def product(row):
                coefficients = jnp.pad(jnp.asarray(row), (0, 4 - i))
                return vector_tree_dot(coefficients, fs)

            partial = y0 + terms.prod(product(tableau.a_lower[i - 1]), step)
            pred = product(tableau.a_predictor[i - 1])
            c = tableau.c[i - 1]
            now = t1 if c == 1 else t0 + c * (t1 - t0)
            gamma = tableau.a_diagonal[i]
            ctx = terms, now, partial, args, step, gamma
            if i == 1:
                dyn, static = eqx.partition(ctx, eqx.is_array)
                state = self.root_finder.init(
                    lambda f, params: (residual(f, params), None),
                    jax.lax.stop_gradient(pred),
                    eqx.combine(jax.lax.stop_gradient(dyn), static),
                    options={},
                    f_struct=jax.eval_shape(lambda: pred),
                    aux_struct=None,
                    tags=frozenset(),
                )
                state = eqxi.nondifferentiable(state, name="thermal_chord")
            result = optx.root_find(
                residual,
                self.root_finder,
                pred,
                ctx,
                options=dict(init_state=state),
                throw=False,
                max_steps=self.root_find_max_steps,
            )
            status = update_result(status, dfx.RESULTS.promote(result.result))
            fs = fs.at[i].set(result.value)
        y1 = partial + gamma * terms.prod(result.value, step)
        ks = jax.vmap(lambda f: terms.prod(f, step))(fs)
        err = vector_tree_dot(jnp.asarray(tableau.b_error), ks)
        err = jnp.where(is_okay(status), err, jnp.inf)
        return y1, err, dict(y0=y0, y1=y1, k=ks), (False, result.value), status


def method():
    root = dfx.with_stepsize_controller_tols(dfx.VeryChord)(linear_solver=ThermalLU())
    return ThermalStages(root_finder=root)


class _He(Helium):
    def solve_HeII_full(self, *args, **kwargs):
        if type(kwargs.get("solver")) is not dfx.Kvaerno3:
            raise ValueError("Unexpected helium integrator")
        return super().solve_HeII_full(*args, **dict(kwargs, solver=method()))


class _H(AtomicHydrogen):
    def solve_TLA(self, *args, **kwargs):
        return super().solve_TLA(*args, solver=method(), **kwargs)


class StageOutput(LocalChemistry):
    def species(self):
        if not self.panels:
            raise ValueError("Use the panel prefix")
        return _He, _H

    def solver(self):
        return method()


def unroll(model):
    return eqx.tree_at(lambda m: m.RecModel, model, StageOutput(model.RecModel))
