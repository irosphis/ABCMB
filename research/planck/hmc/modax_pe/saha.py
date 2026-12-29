"""Evaluate independent post-Saha corrections in short panels up to the same first event."""

import equinox as eqx
import jax
import jax.numpy as jnp
from atomic_rates import Hydrogen, Recombination
from hyrex import constants, recomb_functions
from hyrex.helium import helium_model


def prefix(first, delta, size, point, threshold, width=64):
    """Return the inclusive prefix, with the same padding as the serial chemistry loop.

    Each call returns the corrected and equilibrium fractions at a
    single time. No state from the previous lane enters the calculation.
    Lanes beyond the first hit are discarded even within the final panel.
    """
    if min(size, width) < 1:
        raise ValueError("Require a nonempty grid and positive panel width")
    width = min(size, width)
    padded = ((size + width - 1) // width) * width
    empty = jnp.full((padded,), jnp.inf, dtype=jnp.asarray(first).dtype)
    slots = jnp.arange(width)

    def more(carry):
        i, done, _, _ = carry
        return (i < size) & (~done)

    def produce(carry):
        i, _, values, times = carry
        indices = i + slots
        t = first + delta * jnp.minimum(indices, size - 1)
        xe, ref = jax.vmap(point)(t)
        stop = jnp.min(jnp.where(jnp.abs(xe - ref) > threshold, slots, width))
        use = (slots <= stop) & (indices < size)

        def save(old, x):
            return jax.lax.dynamic_update_slice_in_dim(old, jnp.where(use, x, jnp.inf), i, axis=0)

        return i + width, stop < width, save(values, xe), save(times, t)

    _, _, values, times = jax.lax.while_loop(more, produce, (0, jnp.array(False), empty, empty))
    return values[:size], times[:size]


class Helium(helium_model):
    """Use HyRex's helium rate and the original correction to the equilibrium solution."""

    def post_saha_xHeII(self, starting_lna, args, threshold=1e-5):
        def point(t):
            xhe, dhe = jax.value_and_grad(self.xHeII_post_Saha)(t, args)
            eq = 1 - self.xH1_Saha(t, args) + xhe
            rate = jax.grad(self.helium_dxHeIIdlna)(eq, t, args)
            return eq + dhe / rate, eq

        return prefix(
            starting_lna,
            self.integration_spacing,
            self.concrete_axis_size_postSahaHe.size,
            point,
            threshold,
        )


class AtomicHydrogen(Hydrogen):
    """Differentiate the same effective two-photon rate used by the serial solver."""

    def post_Saha_expansion(self, starting_lna, args, threshold=1e-5):
        inputs, _ = args

        def point(t):
            temp, n, H = inputs.TCMB(t), inputs.nH(t), inputs.H(t)
            eq, ratio = recomb_functions.xe_Saha(temp, n)
            deq = -(constants.rydberg / temp - 1.5) * eq**2 / (2 * eq + ratio)
            rate = jax.grad(self.dxe_dlna_twophoton)(eq, temp, temp, H, n, 0.0)
            return eq + deq / rate, eq

        return prefix(
            starting_lna, self.integration_spacing, self.concrete_axis_size.size, point, threshold
        )


class RecombinationPanels(Recombination):
    """Change two algebraic prefixes. Keep all subsequent ODE solves and transition rules."""

    def get_history(self, args, *unused, **kwargs):
        early = self.lna_axis_full[self.idx_4He_equil]
        xe, t = Helium(early, adjoint=self.adjoint)(args)
        return AtomicHydrogen(
            xe, t, -jnp.log(1 + self.z1), t.lastval, self.twog_redshift, adjoint=self.adjoint
        )(args)


def activate(model):
    """Construct an independent force model without modifying the acceptance instance."""
    if type(model.RecModel) is not Recombination:
        raise ValueError("Require the pinned ABCMB rate model")
    return eqx.tree_at(lambda m: m.RecModel, model, RecombinationPanels(model.RecModel))
