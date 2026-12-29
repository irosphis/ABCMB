"""Check that only a literal projection can take the selected dense-output path."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from . import selected_saves as saves, step_limit
from .events import READ
from .frozen import layout
from .hierarchy import KEEP


def plan(n, columns, directions):
    hook = saves.selector(f"get_{n}_{directions}", columns)
    system = NS(hook=hook, outputs=None, save_states=columns, n_hook=len(columns))
    return NS(system=system, n=n, ns=directions, n2=0, size=n * (directions + 1))


@pytest.mark.parametrize("phase", ["early", 0, 1, 2, 3])
@pytest.mark.parametrize("directions", [0, 1, 2, 4])
def test_projection_commutes_with_dense_output(phase, directions):
    active = layout(phase, True, True).active
    ids = tuple(active.index(i) for i in (READ if directions else KEEP) if i in active)
    p = plan(len(active), ids, directions)
    index = saves.layout(p, NS(implicit=True, explicit=False), NS(save_history=False))
    assert len(index) == (directions + 1) * len(ids)
    r = np.random.default_rng(8291)
    y, end, w, d, h = r.normal(size=(5, p.size))

    def selected(x):
        return np.array(
            [p.system.hook(row, None, None, None) for row in x.reshape(-1, p.n)]
        ).ravel()

    for theta in (0.0, 0.008, 0.387, 1.0, 1.0):

        def extension(y, end, w, d, h):
            return (1.0 - theta) * y + theta * (end + (1.0 - theta) * (w + theta * (d + theta * h)))

        full = extension(y, end, w, d, h)
        compact = extension(*(x[list(index)] for x in (y, end, w, d, h)))
        np.testing.assert_array_equal(compact, selected(full))


@pytest.mark.parametrize("ids", [(), (-1, 1), (3, 2), (1, 1)])
def test_refuse_invalid_selector(ids):
    with pytest.raises(ValueError):
        saves.selector("bad_indices", ids)


def test_reject_fractional_index():
    with pytest.raises(TypeError):
        saves.selector("fractional", (1.5,))


def test_fall_back_for_unverified_observations():
    method = NS(implicit=True, explicit=False)
    opts = NS(save_history=False)
    p = plan(5, (0, 1, 3), 1)
    assert saves.layout(p, method, opts) == (0, 1, 3, 5, 6, 8)
    assert saves.layout(p, method, NS(save_history=True)) is None
    assert saves.layout(p, NS(implicit=True, explicit=True), opts) is None
    p.n2 = 1
    assert saves.layout(p, method, opts) is None
    p.n2 = 0
    p.system.outputs = ()
    assert saves.layout(p, method, opts) is None
    p.system.outputs = None
    p.system.save_states = (1, 2, 3)
    with pytest.raises(ValueError):
        saves.layout(p, method, opts)
    p.system.hook = lambda y, t, p, u: (y[1], y[2], y[3] + u[0])
    assert saves.layout(p, method, opts) is None


def test_sha_guard_and_orthogonal_builds(tmp_path, monkeypatch):
    if step_limit.describe()["max_step"] is not None:
        pytest.skip("Requires the original distribution")
    src = step_limit.source()
    original = src.read_text()
    assert saves.transform(saves.transform(original), undo=True) == original
    for j, options in enumerate(({}, dict(affine=True, coupled=True))):
        folder = tmp_path / str(j)
        step_limit.build(folder, 0.03, selected_saves=True, **options)
        path = folder / "modax" / src.name
        compile(path.read_text(), str(path), "exec")
        with monkeypatch.context() as m:
            m.setattr(step_limit, "source", lambda: path)
            desc = step_limit.describe()
            assert desc["saves"] == "selection"
            assert ("coupling" in desc) == bool(j)
            path.write_text(path.read_text().replace("H3_SIZE =", "N_BAD ="))
            with pytest.raises(ValueError):
                step_limit.describe()
    assert src.read_text() == original
