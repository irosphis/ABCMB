"""Supply a physical clock to the original ABCMB pre-recombination equations."""

import jax
from abcmb.background import BackgroundPreRecomb


class TabulatedTime(BackgroundPreRecomb):
    """Change only the provider of the 10,000 clock knots, before HyRex.

    The parent constructor still evaluates the slopes, today's time,
    expansion rate, temperature and number density using its own methods.
    No original adaptive integration is traced or run on this path.
    """

    _input_clock: jax.Array

    def __init__(self, model, params, table):
        self._input_clock = table
        super().__init__(params, model.species_list, model.RecModel, adjoint=model.adjoint)

    def _tabulate_conformal_time(self, params):
        del params
        return self._input_clock


def supplied(model, params, table):
    if table.ndim != 2 or table.shape[-1] != 10000:
        raise ValueError("Expected ABCMB's batch of conformal time tables")
    return jax.vmap(lambda p, t: TabulatedTime(model, p, t))(params, table)
