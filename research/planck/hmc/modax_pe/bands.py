"""Separate Plik bands of a matched backend change, with all correlations retained."""

import itertools

import numpy as np

EDGES = (30, 200, 600, 1000, 1500, 2000, 2509)
CHANNELS = {0: "TT", 1: "EE", 3: "TE"}


def high_ell(base, new, scale):
    """Decompose the Plik value and the smooth force at fixed physical coordinates.

    At fixed nuisance parameters Plik is quadratic in the spectra. The mean
    of the two spectral gradients gives its exact finite change. Commander
    has no support above ell 29 and SimAll never enters the smooth force.
    """
    np.testing.assert_array_equal(base["rows"], new["rows"])
    mean_gc = (new["gc"] + base["gc"]) * 0.5
    delta_gc = new["gc"] - base["gc"]
    dp = (new["c"] - base["c"]) * mean_gc
    derivatives = "jac" in base and "jac" in new
    if derivatives:
        jac = (new["jac"] - base["jac"]) * mean_gc
        sky = (new["jac"] + base["jac"]) * (delta_gc * 0.5)
    bands = {}
    change = np.zeros(dp.shape[0])
    scale = np.asarray(scale)[:6]
    for i, channel in CHANNELS.items():
        for lo, hi in itertools.pairwise(EDGES):
            ell = np.arange(lo, hi)
            diff = new["c"][:, i, lo:hi] - base["c"][:, i, lo:hi]
            dl = diff * (ell * (ell + 1) / (2.0 * np.pi))
            score = dp[:, i, lo:hi].sum(-1)
            change += score
            info = bands[f"{channel}_{lo}_{hi - 1}"] = {
                "delta_plik": score.tolist(),
                "rms_Dl": np.sqrt(np.mean(dl**2, axis=-1)).tolist(),
                "peak_abs_Dl": np.max(abs(dl), axis=-1).tolist(),
            }
            if derivatives:
                info.update(
                    scaled_force_from_jac=(jac[:, :, i, lo:hi].sum(-1).T * scale).tolist(),
                    scaled_force_from_sky=(sky[:, :, i, lo:hi].sum(-1).T * scale).tolist(),
                )
    actual = new["parts"][:, 0] - base["parts"][:, 0]
    np.testing.assert_allclose(change, actual, rtol=1.0e-7, atol=2.0e-7)
    return {"bands": bands, "max_closure": float(np.max(abs(change - actual)))}
