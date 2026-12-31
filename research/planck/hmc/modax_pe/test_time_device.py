"""Guard the handoff from directly emitted five-field saves to the optical contraction."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from projection import wave_sum
from .time_device import data_for_projection

jax.config.update("jax_enable_x64", True)


class Clock(NamedTuple):
    tau0: jax.Array

    def tau(self, t):
        return t


def test_direct_history_projection():
    ss = SimpleNamespace(
        n_k_cmb=184, k_axis_transfer=jnp.geomspace(1.0e-5, 0.45, 256), k_pivot=0.05
    )
    t = jnp.linspace(0.01, 1.0, 500)
    chi = 1.0 - t[:-1]
    cell = jnp.linspace(0.002, 0.003, len(chi))
    raw = np.random.default_rng(541).normal(size=(1, 2, 200, 500, 5))
    raw[:, :, 184:] = np.nan
    raw[:, :, :, -1] = np.nan
    raw[..., 4] = np.nan
    p = {"A_s": jnp.asarray([2.1e-9, 2.0e-9]), "n_s": jnp.asarray([0.96, 0.97])}
    inputs = Clock(jnp.ones(2)), p
    times = jnp.stack((t, t))[None]
    f = data_for_projection(ss, chi, cell)
    y, s, w = f(jnp.asarray(raw), times, inputs)
    np.testing.assert_array_equal(s, jnp.ones(2))
    v = raw[0, :, :184, :-1, :4].transpose(0, 3, 2, 1) * np.asarray(cell)[None, None, :, None]
    np.testing.assert_allclose(y, v, rtol=4e-14, atol=1.0e-16)
    ref = wave_sum.weights(ss, jnp.ones(2), None, p, None, 128)
    np.testing.assert_allclose(w, ref, rtol=32 * np.finfo(float).eps, atol=1.0e-30)
    with pytest.raises(ValueError, match="observer"):
        f(jnp.asarray(raw[:, :, :184]), times, inputs)


def test_matched_digests_and_contrast(tmp_path):
    from .time_matched import contrast, verified
    import hashlib

    path = tmp_path / "nodes.npz"
    v = np.arange(12)
    np.savez(path, x=v)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    np.testing.assert_array_equal(verified(path, digest)["x"], v)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Mismatch"):
        verified(path, digest)

    row = np.zeros((32, 4))
    ref = dict(
        parts=row,
        delta=row,
        methods=["full", "panels"],
        components=["Plik", "Commander", "SimAll", "prior"],
        input_sha256="ref",
        reconstruction=False,
    )
    for_ref = row.copy()
    for_ref[8, 0] = 1.0
    added = row.copy()
    added[8, 2] = -2.0
    b = dict(ref, parts=for_ref, delta=added)
    q = contrast(ref, b)
    assert q["lowe_changed_scores"] == [0, 1]
    assert q["max_abs_total"] == [1.0, 1.0]
    assert q["max_abs_component"][1] == [1.0, 0.0, 2.0, 0.0]
    with pytest.raises(ValueError, match="Incompatible"):
        contrast(ref, dict(b, methods=["panels", "full"]))
    added[8, 3] = 1e-10
    with pytest.raises(ArithmeticError, match="prior"):
        contrast(ref, b)


def test_native_complement_and_node_shapes():
    from .time_matched import validate

    x = np.arange(32 * 27).reshape(32, 27)
    ref = {"rows": x}
    grid = dict(idx=np.arange(130), angle=np.arange(3761), out=np.arange(2507))
    trial = dict(
        **ref,
        **grid,
        raw=np.zeros((2, 32, 3, 130)),
        low=np.ones((32, 3, 36)),
        pp=np.zeros((32, 3761)),
        scales=np.ones(32),
    )
    validate(trial, trial, ref, grid)
    with pytest.raises(AssertionError):
        validate(dict(trial, rows=x[::-1]), trial, ref, grid)
    with pytest.raises(ValueError, match="grid"):
        validate(dict(trial, scales=trial["scales"] * 1.08), trial, ref, grid)
    with pytest.raises(ValueError, match="Nonfinite"):
        validate(dict(trial, pp=trial["pp"] * np.nan), trial, ref, grid)
