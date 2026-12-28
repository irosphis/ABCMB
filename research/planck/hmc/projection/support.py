"""Static wave band and a differentiable late-source taper on the moving mesh."""

import math

import jax.numpy as jnp

# Fixed reference in Mpc. This never replaces a cosmology's projection distance.
REFERENCE_MPC = 13880.
# Relative to ell, and the first and final tapered wavenumber in inverse Mpc.
BANDS = {"extended": (3500., .10, .12), "compact": (2500., .02, .04)}
START = -math.log(101.)
STOP = -math.log(41.)


def ramp(x):
    a = jnp.clip(x, 0., 1.)
    return a*a*(3.-2.*a)


def window(lna, k, support):
    """Weight each (time, k) before taking JVPs. The end slopes are zero."""
    _, left, right = BANDS[support]
    time_weight = ramp((lna-START)/(STOP-START))
    wave_weight = ramp((k-left)/(right-left))
    return 1.-time_weight[:, None]*wave_weight


def lengths(lna):
    """Exclusive upper bounds. Ignore only entries with identically zero weight."""
    steps = jnp.arange(1, lna.shape[-1]+1, dtype=jnp.int32)
    return jnp.max(jnp.where(lna < STOP, steps, 0), axis=-1)


def macros(support):
    if support == "full":
        return ""
    upper, _, cutoff = BANDS[support]
    return (f"#define BAND_HIGH {upper}\n#define BAND_DISTANCE {REFERENCE_MPC}\n"
            f"#define BAND_LATE {cutoff}\n")
