"""Bind, checkpoint and independently check a changed physical interpolation operator."""

import numpy as np
from projection.multipoles import basis, matrix, replace

from .measure import digest, save


def metadata(name, nodes, ell, weights):
    if name not in ("quintic", "weighted"):
        raise ValueError("Unknown primary spline")
    return dict(
        name=name,
        degree=5,
        variable="Dl" if name == "weighted" else "Cl",
        knots=len(nodes),
        outputs=len(ell),
        last_knot=int(nodes[-1]),
        nodes_sha256=digest(np.asarray(nodes, dtype="<i8")),
        ell_sha256=digest(np.asarray(ell, dtype="<i8")),
        matrix_sha256=digest(weights),
    )


def install(args, report, ss, arrays):
    """Change a dynamic array argument at setup. Both lensing and its JVP read the same map."""
    import jax

    name = getattr(args, "primary_spline", None)
    if name is None:
        return arrays
    nodes, ell = basis(ss)
    table, optics, *rest = arrays
    base = np.asarray(optics[1].multipoles)
    np.testing.assert_array_equal(base, matrix(nodes, ell, degree=3, dl=False))
    weights = matrix(nodes, ell, dl=name == "weighted")
    report["primary_spline"] = metadata(name, nodes, ell, weights)
    save(args.out, "primary-spline", nodes=nodes, ell=ell, weights=weights)
    return jax.block_until_ready((table, replace(optics, weights), *rest))


def check(folder, report):
    """Fail on a lost label, stale matrix, different exterior node or an unrecorded target."""
    path = folder / "primary-spline.npz"
    description = report.get("primary_spline")
    grid = report.get("common_grid")
    if grid and grid.get("primary_spline", "cubic") != (description or {}).get("name", "cubic"):
        raise ValueError("Inconsistent primary spline label on the shared grid")
    if description is None and not path.exists():
        return None
    if not description or not path.is_file():
        raise ValueError("Missing or inconsistent primary spline")
    if grid and (
        grid.get("primary_matrix_sha256") != description["matrix_sha256"]
        or report.get("endpoint_sky") != "ordered-" + grid.get("method", "")
    ):
        raise ValueError("Different primary matrix or angular method on the shared grid")
    if report.get("diagnostic_precision") and not (
        grid
        and grid.get("storage") == "float32"
        and report.get("phase_precision") in ("dss", "sss")
    ):
        raise ValueError("Unverified primary power precision")
    from abcmb.utils import bessel

    name = description["name"]
    nodes = np.asarray(bessel.table_ells(bessel.table_indices(2, 3762)))
    ell = np.arange(2, 3763)
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["nodes"], nodes)
        np.testing.assert_array_equal(f["ell"], ell)
        weights = f["weights"]
    if description != metadata(name, nodes, ell, weights) or weights.dtype != np.float64:
        raise ValueError("Changed primary spline")
    np.testing.assert_allclose(
        weights, matrix(nodes, ell, dl=name == "weighted"), rtol=1.0e-11, atol=1.0e-13
    )
    return name
