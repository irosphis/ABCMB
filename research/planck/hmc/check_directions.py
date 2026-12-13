"""Compare four vs six propagated directions. CPU execution uses a lensed reduced grid."""

import argparse
from time import perf_counter

import jax
import numpy as np
from boltzmann import prepare, stages

from target import CENTER, COSMO_SCALE


def compare(coarse):
    start = perf_counter()
    x = jax.device_put(CENTER[None, :] + np.array([-0.45, 0.45])[:, None] * COSMO_SCALE[None, :])
    m = prepare(x, coarse)
    print(
        "Prepared", perf_counter() - start, "seconds", len(m.PE.k_axis_perturbations), "wavenumbers"
    )
    for skip in (True, False):
        f, _ = stages(m, 101, skip)
        print("Shape", skip, jax.eval_shape(f, x), perf_counter() - start)
        if coarse:
            v, t = map(np.asarray, f(x))
            assert np.isfinite(v).all() and np.isfinite(t).all()
            if skip:
                ref = (v, t)
            else:
                for a, b in zip((v, t), ref):
                    print("Maximum absolute difference", np.max(np.abs(a - b)))
                    np.testing.assert_allclose(a, b, rtol=1.0e-6, atol=1.0e-12)
            np.savez(f"coarse{int(skip)}.npz", c=v, jac=t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coarse", action="store_true")
    compare(ap.parse_args().coarse)
