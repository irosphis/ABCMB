"""A binary grid for the *next* adaptive step of the three HyRex hydrogen phases.

The input cosmology, atomic rates, physical states, proposed-step error test
and all stored times retain FP64. This option only changes step scheduling.
"""

import diffrax as dfx
import jax
from hyrex import hydrogen

from .saha import AtomicHydrogen
from .thermal_dense import _He, bind
from .thermal_lu import LocalChemistry
from .thermal_rodas import _rodas

FRACTION_BITS = 8


def interval(width):
    """Round a positive normal width to a binary grid within 2**-9 relative error."""
    # The step choice is locally constant inside a cell. Keep the incoming
    # clock derivative, including any moving phase boundary, outside this call.
    return jax.lax.reduce_precision(
        jax.lax.stop_gradient(width), exponent_bits=11, mantissa_bits=FRACTION_BITS
    )


class BinaryController(dfx.PIDController):
    def adapt_step_size(self, *args, **kwargs):
        keep, t, u, jump, state, status = super().adapt_step_size(*args, **kwargs)
        return keep, t, t + interval(u - t), jump, state, status


def controller(c):
    """Only the default controller in the pinned HyRex hydrogen methods is supported."""
    if not (
        type(c) is dfx.PIDController
        and c.dtmin is None
        and c.dtmax is None
        and c.pcoeff == 0
        and c.icoeff == 1
        and c.dcoeff == 0
    ):
        raise ValueError("Expected the default HyRex controller without imposed step bounds")
    return BinaryController(c.rtol, c.atol)


def advance(*args, stepsize_controller, **kwargs):
    return _rodas(*args, stepsize_controller=controller(stepsize_controller), **kwargs)


class ClockedHydrogen(AtomicHydrogen):
    solve_emla_twophoton = bind(hydrogen.hydrogen_model.solve_emla_twophoton, advance)
    solve_emla = bind(hydrogen.hydrogen_model.solve_emla, advance)
    solve_TLA = bind(hydrogen.hydrogen_model.solve_TLA, advance)


class ClockedChemistry(LocalChemistry):
    def species(self):
        if not self.panels:
            raise ValueError("Require the panel prefix")
        return _He, ClockedHydrogen
