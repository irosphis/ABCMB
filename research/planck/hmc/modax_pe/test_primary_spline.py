"""The changed angular spectrum must be attributable, resumable and visible at analysis."""

import argparse
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .endpoint_plan import check_spline, spline_option
from .primary_spline import install, check
from .stream_analysis import sky_source


class Optics(NamedTuple):
    multipoles: jax.Array
    marker: jax.Array


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("kind", ["quintic", "weighted"])
def test_bind_verify_and_label(tmp_path, split, kind):
    from projection.multipoles import basis, matrix
    from abcmb.utils import bessel

    with jax.enable_x64(True):
        ss = SimpleNamespace(
            lensing_ells_indices=bessel.table_indices(2, 3762), lensing_ells=jnp.arange(2, 3763)
        )
        n, ell = basis(ss)
        base = matrix(n, ell, degree=3, dl=False)
        optics = Optics(jnp.asarray(base), jnp.array(3.0))
        args = SimpleNamespace(out=tmp_path, primary_spline=kind)
        arrays = (jnp.asarray(2.0), (jnp.asarray(1.0), optics))
        if split:
            arrays += ((),)
        log = {}
        assert install(SimpleNamespace(), log, ss, arrays) is arrays and not log
        assert check(tmp_path, log) is None
        result = install(args, log, ss, arrays)
        assert len(result) == len(arrays)
        np.testing.assert_array_equal(
            result[1][1].multipoles, matrix(n, ell, dl=kind == "weighted")
        )
        np.testing.assert_array_equal(optics.multipoles, base)
        assert result[1][1].marker == 3.0
        checked = check(tmp_path, log)
        assert checked == kind
        assert sky_source(split, None, spline=checked).endswith("-" + kind)
        with pytest.raises(ValueError):
            check(tmp_path, {})
        if split:
            shared = dict(
                storage="float32",
                primary_spline=kind,
                method="offset",
                primary_matrix_sha256=log["primary_spline"]["matrix_sha256"],
            )
            combined = dict(
                log,
                common_grid=shared,
                diagnostic_precision=True,
                phase_precision="sss",
                endpoint_sky="ordered-offset",
            )
            assert check(tmp_path, combined) == kind
            wide = dict(
                combined,
                endpoint_sky="ordered-offset-batch",
                common_grid={**shared, "method": "offset-batch"},
            )
            assert check(tmp_path, wide) == kind
            with pytest.raises(ValueError, match="angular"):
                check(tmp_path, dict(wide, common_grid=shared))
            with pytest.raises(ValueError, match="label"):
                check(tmp_path / "lost", {"common_grid": shared})
            assert sky_source(True, shared, "sss", kind).endswith("-sss-" + kind)
            for field in ("primary_matrix_sha256", "method", "storage"):
                with pytest.raises(ValueError):
                    check(tmp_path, dict(combined, common_grid={**shared, field: "stale"}))
        else:
            with pytest.raises(ValueError):
                sky_source(False, {"storage": "float64"}, spline=kind)
        log["primary_spline"]["matrix_sha256"] = "0000"
        with pytest.raises(ValueError, match="Changed"):
            check(tmp_path, log)


def test_incompatible_targets():
    parser = argparse.ArgumentParser()
    spline_option(parser)
    options = parser.parse_args(["--primary-spline", "quintic"])
    for method in ("spin-combined", "ordered-offset", "spin-offset"):
        options.endpoint_sky = method
        check_spline(parser, options)
    options.common_grid = True
    with pytest.raises(SystemExit):
        check_spline(parser, options)
    options.endpoint_sky = "ordered-offset"
    check_spline(parser, options)
    for key, value in (
        ("ode_precision", "single"),
        ("endpoint_sky", "packed"),
        ("compare_values", True),
    ):
        with pytest.raises(SystemExit):
            check_spline(parser, SimpleNamespace(**{**vars(options), key: value}))


def test_only_the_shared_operator_uses_wide_wigner_batches():
    from .endpoint_plan import projection_pair

    sky = "ordered-offset-batch"
    with pytest.raises(ValueError, match="common"):
        projection_pair(sky, False)
    assert projection_pair(sky, True) == ("ordered-offset", "offset-batch")
    assert projection_pair("ordered-grouped", True) == ("ordered-grouped", "grouped")
    assert projection_pair("spin-offset", False) == ("spin-offset", None)
    parser = argparse.ArgumentParser()
    for primary in (None, "quintic"):
        args = SimpleNamespace(primary_spline=primary, endpoint_sky=sky, common_grid=False)
        with pytest.raises(SystemExit):
            check_spline(parser, args)
        args.common_grid = True
        check_spline(parser, args)
