"""Forward-mode saves with one scatter index per derivative direction.

This opt-in adapter targets Diffrax 0.7.1 and Equinox 0.13.2. It is local
to the perturbation solve. No library functions are replaced globally.
"""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp

DIRECTION_AXIS = "abcmb_jvp_direction"


@jax.custom_jvp
def _write(history, index, value):
    return history.at[index].set(value, mode="drop")


@_write.defjvp
def _write_jvp(primals, tangents):
    history, index, value = primals
    dhistory, _, dvalue = tangents
    # A shared index makes the direction axis part of the scatter window.
    # Give each direction its own identical index so it becomes a batch
    # axis. XLA can then update [direction, k, chain, time, state] in place.
    try:
        direction = jax.lax.axis_index(DIRECTION_AXIS)
    except NameError:
        dindex = index  # Ordinary single-direction jvp outside jvp_stage.
    else:
        dindex = jnp.where(direction >= 0, index, history.shape[0])
    return _write(*primals), _write(dhistory, dindex, dvalue)


def _masked_write(pred, history, value, index, *, kwargs, makes_false_steps):
    # Equinox combines the activity masks of both loops before this call.
    # Inactive lanes write past the end with mode="drop".
    if kwargs:
        raise ValueError("Expected a plain time-indexed Diffrax save")
    return _write(history, jnp.where(pred, index, history.shape[0]), value)


class _History:
    """Intercept only the position update in Diffrax's SaveAt(ts=...) loop."""

    def __init__(self, buffer):
        self.buffer = buffer

    @property
    def at(self):
        return self

    def __getitem__(self, index):
        return _Entry(self.buffer, index)


class _Entry:
    def __init__(self, buffer, index):
        self.buffer, self.index = buffer, index

    def set(self, value):
        return self.buffer._op(True, self.index, value, _masked_write, {}, True)


def _inner_loop(cond, body, initial, **kwargs):
    def save(state):
        return body(eqx.tree_at(lambda s: s.ys, state, _History(state.ys)))

    return eqx.internal.while_loop(cond, save, initial, kind="lax", **kwargs)


class IndexedForwardMode(diffrax.ForwardMode):
    """Specialized for a single array saved at prescribed times by FixedIterKvaerno5."""

    def loop(self, *, throw, passed_solver_state, passed_controller_state, **kwargs):
        return self._loop(
            inner_while_loop=_inner_loop,
            outer_while_loop=eqx.Partial(eqx.internal.while_loop, kind="lax"),
            **kwargs,
        )
