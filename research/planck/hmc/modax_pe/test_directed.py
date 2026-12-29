"""Check directed fill, the two-way index mapping and simultaneous linear solves."""

import numpy as np
import pytest

from . import directed, frozen, step_limit


def pattern(a):
    return tuple(tuple(map(int, np.flatnonzero(row))) for row in a)


def check_fill(matrix, layout):
    a = matrix.copy()
    np.fill_diagonal(a, True)
    active = set(range(len(a)))
    assert len(set(layout.order)) == len(a)
    for k in layout.order:
        active.remove(k)
        left = [i for i in active if a[i, k]]
        right = [j for j in active if a[k, j]]
        a[np.ix_(left, right)] = True
    slots = layout.slot_table()
    np.testing.assert_array_equal(slots >= 0, a)
    np.testing.assert_array_equal(np.sort(slots[a]), np.arange(layout.nnz))
    np.testing.assert_array_equal(slots[layout.row_origin, layout.row_origin], layout.diag_ptr)


@pytest.mark.parametrize("phase", ["early", 2, 3])
def test_hierarchy_structure(phase):
    from modax._sparse_direct import analyse

    a = frozen.layout(phase, True, True).pattern
    key = pattern(a)
    native = analyse(key)
    candidate = directed.layout(key)
    check_fill(a, candidate)
    assert candidate.nnz < native.nnz
    assert np.all(np.array(candidate.flop_counts()) < np.array(native.flop_counts()))
    assert directed.solver(key).layout.order == candidate.order
    assert directed.solver(key) is directed.solver(key)


@pytest.mark.parametrize("n", [1, 7, 16, 32])
def test_nonsymmetric_solve(n):
    rng = np.random.default_rng(19031 + n)
    a = rng.random((n, n)) < 0.14
    layout = directed.layout(pattern(a))
    check_fill(a, layout)
    # Independently reconstruct the two triangular systems in elimination
    # order, and apply them through the layout's physical row locations.
    full = rng.normal(size=a.shape) * a
    full += np.diag(1 + np.sum(np.abs(full), axis=1))
    rhs = rng.normal(size=(n, 5))
    perm = layout.order
    mat = full[np.ix_(perm, perm)].copy()
    for k in range(n):
        mat[k + 1 :, k] /= mat[k, k]
        mat[k + 1 :, k + 1 :] -= np.outer(mat[k + 1 :, k], mat[k, k + 1 :])
    ptr, pivots = layout.row_ptr, layout.diag_ptr
    factors = mat[np.repeat(np.arange(n), np.diff(ptr)), layout.col_ind]
    out = rhs.copy()
    for i, row in enumerate(perm):
        for slot in range(ptr[i], pivots[i]):
            out[row] -= factors[slot] * out[layout.col_origin[slot]]
    for i in reversed(range(n)):
        row = perm[i]
        for slot in range(pivots[i] + 1, ptr[i + 1]):
            out[row] -= factors[slot] * out[layout.col_origin[slot]]
        out[row] /= factors[pivots[i]]
    np.testing.assert_allclose(full @ out, rhs, atol=2e-14, rtol=2e-14)


def test_build_flag(tmp_path, monkeypatch):
    for i, flags in enumerate(
        ({}, {"affine": True, "coupled": True, "selected_saves": True, "stage_fields": True})
    ):
        dest = tmp_path / str(i)
        step_limit.build(dest, 0.03, directed=True, **flags)
        with monkeypatch.context() as active:
            active.setattr(step_limit, "source", lambda dest=dest: dest / "modax" / "_generated.py")
            summary = step_limit.describe()
            assert summary["max_step"] == 0.03
            assert summary["ordering"] == "directed"
            assert ("coupling" in summary) == bool(i)


@pytest.mark.parametrize("bad", [(), ((1,),), ((-1,),)])
def test_invalid_graph(bad):
    with pytest.raises(ValueError):
        directed.order(bad)


def test_ordering_probe_has_isolated_reader_tags(tmp_path, monkeypatch):
    from .reader import _specialization

    controls = {}
    for order in (True, False):
        for window in (True, False):
            system, _ = _specialization(
                1,
                False,
                True,
                "fp32",
                True,
                "early",
                True,
                directed_control=order,
                window_control=window,
            )
            controls[order, window] = system
    assert len({id(s.hook) for s in controls.values()}) == 4
    for (order, window), s in controls.items():
        assert getattr(s.hook, "_abcmb_directed", False) is order
        assert getattr(s.hook, "_abcmb_window", False) is window
        assert s.hook._abcmb_selection == controls[False, False].hook._abcmb_selection
        assert s.rhs is controls[False, False].rhs

    with pytest.raises(ValueError, match="native unrolled"):
        step_limit.build(
            tmp_path / "bad", 0.03, probe_directed=True, directed=True, selected_saves=True
        )
    dest = tmp_path / "probe"
    step_limit.build(dest, 0.03, probe_directed=True, probe_window=True, selected_saves=True)
    path = dest / "modax" / "_generated.py"
    compile(path.read_text(), str(path), "exec")
    monkeypatch.setattr(step_limit, "source", lambda: path)
    description = step_limit.describe()
    assert description["ordering"] == "probe" and description["ceiling_scope"] == "probe"
    assert description["saves"] == "selection" and "jacobian" not in description
