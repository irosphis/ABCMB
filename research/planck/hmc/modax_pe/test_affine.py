"""Compare the direct sparse generator with the unmodified physical callback."""

import ast
from types import SimpleNamespace

import numpy as np
import pytest

from . import affine, frozen, step_limit
from .compact import reduced_rhs
from .hierarchy import PATTERN


@pytest.mark.parametrize("compact,split", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("phase,gate", [(0, 0), (1, 1), (2, 2), (3, 3), ("early", 0), ("early", 1)])
def test_every_column(phase, gate, compact, split):
    form = frozen.layout(phase, compact, split)
    coordinates, entries = affine.extract(form.rhs)
    np.testing.assert_array_equal(coordinates, np.argwhere(form.pattern))
    rng = np.random.default_rng(364)
    n = len(form.active)
    p = np.r_[
        0.037,
        gate,
        1.0,
        [0.08, 0.12, 0.01, 0.02, 0.3, 19.0] if compact else [],
        rng.normal(size=len(form.frozen)),
    ]
    u = (
        np.array([5.0, 4.0, -0.3, 0.11, -1.3, 0.005, 0.17, 0.22])
        if compact
        else rng.normal(size=60)
    )
    y = rng.normal(size=n)
    t = -5.4
    matrix = np.zeros_like(form.pattern, dtype=np.float64)
    matrix[tuple(np.asarray(coordinates).T)] = entries(y, t, p, u)
    np.testing.assert_array_equal(entries(y, t, p, u), entries(-7 * y, t, p, u))
    # Each complex step isolates one column without cancellation from
    # entry-state offsets, even when a row reads many frozen moments.
    exact = np.asarray(
        [np.imag(form.rhs(y + 1.0e-25j * v, t, p, u)) / 1.0e-25 for v in np.eye(n)]
    ).T
    np.testing.assert_allclose(matrix, exact, rtol=1e-13, atol=1e-12)


@pytest.mark.parametrize(
    "expr", ["y[0]*y[1]", "t/y[3]", "y[2] if y[0] else y[1]", "math.sin(y[3])", "y[i]", "z*z"]
)
def test_reject_nonlinear(expr):
    with pytest.raises(ValueError):
        affine._coefficients(ast.parse(expr, mode="eval").body, {"z": {3: "1.0"}})


@pytest.mark.parametrize("split", [False, True])
def test_union(split):
    rhs = reduced_rhs(split)
    coords, entries = affine.extract(rhs)
    np.testing.assert_array_equal(coords, np.argwhere(PATTERN))
    for gate in range(4):
        u = (5.0, 4.0, -0.3, 0.11, -1.3, 0.005, 0.17, 0.22)
        p = (0.037, gate, 1.0, 0.08, 0.12, 0.01, 0.02, 0.3, 19.0)
        n = len(PATTERN)
        y = np.random.default_rng(113 + gate).normal(size=n)
        a = np.zeros((n, n))
        a[tuple(np.asarray(coords).T)] = entries(y, -5.4, p, u)
        exact = np.asarray(
            [np.imag(rhs(y + 1.0e-25j * v, -5.4, p, u)) / 1.0e-25 for v in np.eye(n)]
        ).T
        np.testing.assert_allclose(a, exact, rtol=1e-13, atol=1e-12)


def test_colour_control():
    from .reader import _specialization

    for tag in (None, "early", 2, 3):
        args = (1, False, True, "fp32", True, tag, True)
        direct, _ = _specialization(*args)
        coloured, _ = _specialization(*args, colour_control=True)
        assert direct is not coloured
        assert direct.sparsity == coloured.sparsity
        assert hasattr(direct.rhs, "_abcmb_interval")
        assert not hasattr(coloured.rhs, "_abcmb_interval")
        assert direct.rhs.__code__.co_code == coloured.rhs.__code__.co_code
        assert direct.rhs.__code__.co_consts == coloured.rhs.__code__.co_consts


def test_layout_validation():
    from modax._sparse_direct import analyse, compressed_jacobian
    from modax._sparsity import normalize_sparsity

    form = frozen.layout("early", True, True)
    n = len(form.active)
    pattern = normalize_sparsity(form.pattern, n)
    plan = SimpleNamespace(system=SimpleNamespace(rhs=form.rhs), pattern=pattern, n=n)
    pack = compressed_jacobian(pattern, analyse(pattern, "amd"))
    slots, _ = affine.packing(plan, pack)
    assert len(set(slots)) == form.pattern.sum() == 346
    assert max(slots) < pack.size
    plan.pattern = ((),) + pattern[1:]
    with pytest.raises(ValueError, match="declared pattern"):
        affine.packing(plan, pack)


def test_isolation(tmp_path, monkeypatch):
    if step_limit.describe()["max_step"] is not None:
        pytest.skip("Build the experiment from an original installation")
    original = step_limit.source().read_bytes()
    for enabled, rolled in ((False, False), (True, False), (False, True), (True, True)):
        folder = tmp_path / f"{enabled}-{rolled}"
        step_limit.build(folder, 0.03, affine=enabled, rolled=rolled)
        path = folder / "modax" / "_generated.py"
        compile(path.read_text(), str(path), "exec")
        with monkeypatch.context() as m:
            m.setattr(step_limit, "source", lambda: path)
            desc = step_limit.describe()
            assert desc["max_step"] == 0.03
            assert desc.get("stages") == ("rolled" if rolled else None)
            assert desc.get("jacobian") == ("abcmb_affine" if enabled else None)
            path.write_text(path.read_text() + "\n")
            with pytest.raises(ValueError, match="Unrecognized"):
                step_limit.describe()
    assert step_limit.source().read_bytes() == original
