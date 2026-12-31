"""Keep Kvaerno3 and VeryChord, specialize only the FP64 CPU linear algebra."""

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
import lineax as lx
from atomic_rates import Hydrogen, Recombination
from hyrex.helium import helium_model

from .saha import AtomicHydrogen, Helium, RecombinationPanels


def factors(a):
    """Store the original coefficients for a separate transposed solve."""
    if a.shape not in ((1, 1), (2, 2)) or a.dtype != jnp.float64:
        raise ValueError("Expected one or two FP64 thermal coordinates")
    if a.shape == (1, 1):
        return (a,)
    pivot = abs(a[1, 0]) > abs(a[0, 0])
    row = jnp.where(pivot, a[::-1], a)
    lower = row[1, 0] / row[0, 0]
    return a, pivot, row[0, 0], row[0, 1], lower, row[1, 1] - lower * row[0, 1]


class ThermalLU(lx.AbstractLinearSolver):
    """Real, unbatched chord systems. Lineax handles JVPs and nonfinite results."""

    def init(self, operator, options):
        return factors(operator.as_matrix())

    def compute(self, state, vector, options):
        if len(state) == 1:
            if vector.shape not in ((), (1,)):
                raise ValueError("A scalar thermal residual is required")
            x = vector / state[0][0, 0]
        else:
            if vector.shape != (2,):
                raise ValueError("Expected the electron fraction and matter temperature")
            _, flip, a, b, lower, d = state
            y = jnp.where(flip, vector[::-1], vector)
            temperature = (y[1] - lower * y[0]) / d
            electron = (y[0] - b * temperature) / a
            x = jnp.stack([electron, temperature])
        return x, lx.RESULTS.successful, {}

    def transpose(self, state, options):
        return factors(state[0].T), {}

    def conj(self, state, options):
        return state, {}

    def assume_full_rank(self):
        return True


def method():
    root = dfx.with_stepsize_controller_tols(dfx.VeryChord)(linear_solver=ThermalLU())
    return dfx.Kvaerno3(root_finder=root)


class _HeliumSolve:
    def solve_HeII_full(self, *args, **kwargs):
        # HyRex 0.2.0 constructs its own solver at the end of the helium prefix.
        if type(kwargs.get("solver")) is not dfx.Kvaerno3:
            raise TypeError("Expected the standard helium solver")
        return super().solve_HeII_full(*args, **dict(kwargs, solver=method()))


class _LateSolve:
    def solve_TLA(self, *args, **kwargs):
        # The three-level atom phase uses a separate default solver.
        return super().solve_TLA(*args, solver=method(), **kwargs)


class _Helium(_HeliumSolve, helium_model):
    pass


class _Hydrogen(_LateSolve, Hydrogen):
    pass


class _PanelHelium(_HeliumSolve, Helium):
    pass


class _PanelHydrogen(_LateSolve, AtomicHydrogen):
    pass


class LocalChemistry(Recombination):
    """Use the existing rate tables, prefix, step controller, events and output grid."""

    panels: bool = eqx.field(static=True)

    def __init__(self, original):
        if type(original) not in (Recombination, RecombinationPanels):
            raise TypeError("Requires the pinned ABCMB atomic rate model")
        super().__init__(original)
        self.panels = type(original) is RecombinationPanels

    def solver(self):
        return method()

    def species(self):
        return (_PanelHelium, _PanelHydrogen) if self.panels else (_Helium, _Hydrogen)

    def get_history(self, args, *unused, **kwargs):
        he, h = self.species()
        early = self.lna_axis_full[self.idx_4He_equil]
        xe, t = he(early, adjoint=self.adjoint)(args)
        return h(xe, t, -jnp.log(1 + self.z1), t.lastval, self.twog_redshift, adjoint=self.adjoint)(
            args, solver=self.solver()
        )


def inline_lu(model):
    """Switch the local rate model only. No changes to the installed HyRex package."""
    return eqx.tree_at(lambda m: m.RecModel, model, LocalChemistry(model.RecModel))
