"""Allocate local truncation error to observed multipoles on the ABCMB state layout.

This tests the weighting strategy of DISCO-CMB 1.1, not an identity
between its polarization hierarchy and ABCMB's G moments. The dynamics,
physical transitions, initial conditions and output grid stay fixed.
"""

import numpy as np

from .hierarchy import N

NAMES = ("nominal", "prefix", "weighted", "adaptive")
LIMBER = 0.50232097996148495
ATOL = 1.0e-4
RTOL = 1.0e-4
RADIATION_TAIL = 0.01


def policy(name):
    if name not in NAMES:
        raise ValueError("Unknown physical error controller")
    return dict(
        norm="sources" if name in ("weighted", "adaptive") else "abcmb",
        ceiling="first-save" if name in ("prefix", "adaptive") else "throughout",
    )


def scales(k, batch):
    """Return a common state scaling and one diagonal error metric per trajectory.

    The underlying modax pair remains (atol, rtol)=(1e-6, 1e-4).
    Multiplying the state of this homogeneous linear system by 0.01
    makes its physical absolute tolerance 1e-4. The velocity and
    quadrupole conversion factors apply to the absolute-error regime.
    """
    k = np.asarray(k, dtype=np.float64)
    if (
        k.ndim != 1
        or not k.size
        or not np.all(np.isfinite(k) & (k > 0))
        or type(batch) != int
        or batch < 1
    ):
        raise ValueError("Require a finite positive wave vector and batch")
    w = np.ones((len(k), N))
    # Temperature and ultra-relativistic dipoles are 4 theta/(3 k).
    w[:, 5] = w[:, 29] = 4.0 / (3.0 * k)
    w[:, 30] = 2.0
    # F2=2 sigma. The equivalent collision term has E2=(G0+G2)/6.
    # Bound the absolute E2 error by the norm of its two coefficients
    # times ||(dG0,dG2)||, since modax accepts diagonal weights only.
    pol = np.clip(1.0 / k, 1.0, 1.0e4)
    w[:, 6] = 2.0 * pol
    w[:, 17] = w[:, 19] = np.sqrt(2.0) / 6.0 * pol
    # Retain all massive-bin equations and their metric feedback.
    # Only remove those bins from the RMS test. Late fluid states
    # 100:103 still carry unit weights after the transition.
    w[:, 46:100] = 0.0
    # Use the ABCMB boundary between CMB and additional matter modes.
    w[k > LIMBER, 4:100] = RADIATION_TAIL
    return np.full(len(k), 1.0e-6 / ATOL), np.repeat(w, batch, axis=0)


def record():
    return dict(
        absolute=ATOL,
        relative=RTOL,
        tail_start=LIMBER,
        radiation_tail=RADIATION_TAIL,
        controllers={name: policy(name) for name in NAMES},
    )
